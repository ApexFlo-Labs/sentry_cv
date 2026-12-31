/* One full-frame request per camera. DL Streamer 2026.2 takes the shared
 * transform mutex before waiting for a VA image. Reserve capacity upstream,
 * leaving one of det-shared's six single-frame requests as headroom.
 * Only the camera's leaky queue task waits here. Never enter GStreamer,
 * inference or logging with the scheduler mutex held. */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { DETECTOR_LIMIT = 5, DETECTOR_TIMEOUT = 5 };

typedef struct DetectorSlot {
    int index;
    int busy, expired, waiting, superseded;
    struct timespec started;
    struct DetectorSlot *next;
} DetectorSlot;

static pthread_mutex_t detector_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t detector_changed = PTHREAD_COND_INITIALIZER;
static DetectorSlot *first_camera, *last_camera;
static int detector_used;

static int detector_late(DetectorSlot *cam, struct timespec now) {
    time_t seconds = now.tv_sec - cam->started.tv_sec;
    return seconds > DETECTOR_TIMEOUT ||
           (seconds == DETECTOR_TIMEOUT && now.tv_nsec >= cam->started.tv_nsec);
}

/* A newer frame is entering the leaky one-frame queue. Retire its predecessor
 * if the queue task is still waiting for admission. Never reclaim GPU storage
 * on timeout: only the corresponding detector output can retire that request. */
static int detector_arrival(void *pad, ProbeInfo *info, void *data) {
    DetectorSlot *cam = data;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    pthread_mutex_lock(&detector_lock);
    if (cam->waiting) {
        cam->superseded = 1;
        pthread_cond_broadcast(&detector_changed);
    }
    int warn = cam->busy && !cam->expired && detector_late(cam, now);
    if (warn) cam->expired = 1;
    pthread_mutex_unlock(&detector_lock);
    if (warn)
        fprintf(stderr, "det-shared branch %d: inference exceeded %d s, pausing submissions until completion\n",
                cam->index, DETECTOR_TIMEOUT);
    return PROBE_OK;
}

/* FIFO of ready branches. Each branch has one queue task, hence at most one
 * waiter. The condition wait releases the lock; a silent camera gets no turn. */
static int detector_enter(void *pad, ProbeInfo *info, void *data) {
    DetectorSlot *cam = data;
    struct timespec deadline;
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    deadline.tv_sec += DETECTOR_TIMEOUT;
    pthread_mutex_lock(&detector_lock);
    if (cam->waiting || cam->expired) {
        pthread_mutex_unlock(&detector_lock);
        return 0;  /* GST_PAD_PROBE_DROP */
    }
    cam->waiting = 1;
    cam->superseded = 0;
    // A camera cannot enter the ready list until its previous job finishes.
    // It must never occupy the head of the list waiting for its own GPU work.
    while (cam->busy && !cam->superseded) {
        if (pthread_cond_clockwait(&detector_changed, &detector_lock, CLOCK_MONOTONIC, &deadline)) {
            cam->waiting = 0;
            pthread_mutex_unlock(&detector_lock);
            return 0;
        }
    }
    if (cam->superseded) {
        cam->waiting = 0;
        pthread_mutex_unlock(&detector_lock);
        return 0;
    }
    cam->next = NULL;
    if (last_camera) last_camera->next = cam;
    else first_camera = cam;
    last_camera = cam;

    int rc = 0;
    while (!cam->superseded && (first_camera != cam || detector_used >= DETECTOR_LIMIT)) {
        rc = pthread_cond_clockwait(&detector_changed, &detector_lock, CLOCK_MONOTONIC, &deadline);
        if (rc) break;
    }
    DetectorSlot *previous = NULL;
    for (DetectorSlot *p = first_camera; p != cam; p = p->next) previous = p;
    if (previous) previous->next = cam->next;
    else first_camera = cam->next;
    if (last_camera == cam) last_camera = previous;
    cam->waiting = 0;
    int admitted = !rc && !cam->superseded;
    if (admitted) {
        clock_gettime(CLOCK_MONOTONIC, &cam->started);
        cam->busy = 1;
        detector_used++;
    }
    if (first_camera && detector_used < DETECTOR_LIMIT) pthread_cond_broadcast(&detector_changed);
    pthread_mutex_unlock(&detector_lock);
    return admitted ? PROBE_OK : 0;
}

static int detector_leave(void *pad, ProbeInfo *info, void *data) {
    DetectorSlot *cam = data;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    pthread_mutex_lock(&detector_lock);
    int fresh = cam->busy && !cam->expired && !detector_late(cam, now);
    if (cam->busy) {
        cam->busy = cam->expired = 0;
        detector_used--;
        pthread_cond_broadcast(&detector_changed);
    }
    pthread_mutex_unlock(&detector_lock);
    return fresh ? PROBE_OK : 0;
}

/* Detector branches live for the engine lifetime, including idle/reused slots. */
void detector_reuse(void *data) {
    DetectorSlot *cam = data;
    pthread_mutex_lock(&detector_lock);
    cam->expired = cam->busy;
    cam->superseded = 1;
    pthread_cond_broadcast(&detector_changed);
    pthread_mutex_unlock(&detector_lock);
}

void *detector_attach(int index, void *arrival, void *sink, void *src) {
    DetectorSlot *cam = calloc(1, sizeof(*cam));
    if (!cam) return 0;
    cam->index = index;
    if (!gst_pad_add_probe(arrival, PROBE_TYPE_BUFFER, detector_arrival, cam, NULL) ||
        !gst_pad_add_probe(sink, PROBE_TYPE_BUFFER, detector_enter, cam, NULL) ||
        !gst_pad_add_probe(src, PROBE_TYPE_BUFFER, detector_leave, cam, NULL)) return NULL;
    return cam;
}
