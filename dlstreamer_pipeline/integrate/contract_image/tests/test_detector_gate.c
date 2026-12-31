/* gcc -Wall -pthread -o /tmp/test_detector_gate tests/test_detector_gate.c && /tmp/test_detector_gate */
#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <unistd.h>

typedef struct { int type; unsigned long id; void *data; } ProbeInfo;
typedef int (*ProbeFunc)(void *, ProbeInfo *, void *);
#define PROBE_TYPE_BUFFER (1 << 4)
#define PROBE_OK 1
static unsigned long gst_pad_add_probe(void *p, int mask, ProbeFunc cb, void *data, void *destroy) {
    return 1;
}
#include "../../gatesc/detector_gate.h"

static int submit(DetectorSlot *cam) {
    detector_arrival(NULL, NULL, cam);
    return detector_enter(NULL, NULL, cam);
}

static int finish(DetectorSlot *cam) {
    return detector_leave(NULL, NULL, cam);
}

static void *wait_turn(void *data) {
    return (void *)(long)submit(data);
}

static pthread_t enqueue(DetectorSlot *cam) {
    pthread_t task;
    assert(!pthread_create(&task, NULL, wait_turn, cam));
    for (int i = 0; i < 1000; i++) {
        pthread_mutex_lock(&detector_lock);
        int waiting = cam->waiting;
        pthread_mutex_unlock(&detector_lock);
        if (waiting) return task;
        usleep(1000);
    }
    assert(0 && "camera did not queue");
}

static void joined(pthread_t task, int expected) {
    void *result;
    assert(!pthread_join(task, &result));
    assert((long)result == expected);
}

int main(void) {
    alarm(10);
    DetectorSlot cams[12] = {0};
    for (int i = 0; i < 12; i++) cams[i].index = i;

    // Hold one output for a simulated 31 seconds. No second request from it,
    // no premature release, and the other eleven can still take their turns.
    assert(submit(&cams[11]));
    cams[11].started.tv_sec -= 31;
    assert(!submit(&cams[11]));
    for (int i = 0; i < 11; i++) {
        assert(submit(&cams[i]));
        assert(finish(&cams[i]));
    }
    assert(detector_used == 1);
    assert(!finish(&cams[11]));
    assert(submit(&cams[11]));
    assert(finish(&cams[11]));

    // Fill the admission limit. Replacing a queued frame removes its waiter,
    // and the first camera to complete cannot jump ahead of the next waiter.
    for (int i = 0; i < DETECTOR_LIMIT; i++) assert(submit(&cams[i]));
    pthread_t a = enqueue(&cams[6]), b = enqueue(&cams[7]), c = enqueue(&cams[8]);
    detector_arrival(NULL, NULL, &cams[7]);
    joined(b, 0);
    assert(finish(&cams[0]));
    joined(a, PROBE_OK);
    assert(finish(&cams[1]));
    joined(c, PROBE_OK);
    for (int i = 2; i < DETECTOR_LIMIT; i++) assert(finish(&cams[i]));
    assert(finish(&cams[6]));
    assert(finish(&cams[8]));

    // One busy branch must not sit at the front of the ready queue.
    assert(submit(&cams[0]));
    a = enqueue(&cams[0]);
    assert(submit(&cams[1]));
    assert(finish(&cams[1]));
    detector_reuse(&cams[0]);
    joined(a, 0);
    assert(!finish(&cams[0]));
    assert(submit(&cams[0]));
    cams[0].started.tv_sec -= DETECTOR_TIMEOUT;
    assert(!finish(&cams[0]));
    assert(!detector_used && !first_camera && !last_camera);
    return 0;
}
