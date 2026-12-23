/* Unit test of the motion gate logic in cmotion.c (review fix F1, 2026-12-09), without GStreamer: the few GStreamer
   calls cmotion.c uses are stubbed; a "buffer" is just the number of boxes on it.
   gcc -O2 -o /tmp/test_motion_gate tests/test_motion_gate.c && /tmp/test_motion_gate */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { void *data; } ProbeInfo;
typedef unsigned long GType;
typedef void *gpointer;
typedef struct { int i; } Mtd;
#define PROBE_OK 1
#define PROBE_TYPE_BUFFER 1
typedef struct { int boxes; } FakeBuf;  /* boxes labelled "motion" = motion regions; others = detections */
typedef struct { int motion, det; } Fake;
static unsigned long gst_pad_add_probe(void *p, int t, void *f, void *d, void *n) { return 1; }
static void *gst_buffer_get_analytics_relation_meta(void *b) { return b; }
static GType gst_analytics_od_mtd_get_mtd_type(void) { return 1; }
static int gst_analytics_relation_meta_iterate(void *rm, gpointer *state, GType t, Mtd *m) {
    Fake *f = rm; long i = (long)*state;
    if (i >= f->motion + f->det) return 0;
    m->i = (int)i; *state = (gpointer)(i + 1); return 1;
}
static Fake *cur;
static unsigned gst_analytics_od_mtd_get_obj_type(Mtd *m) { return m->i < cur->motion ? 1 : 2; }
static const char *g_quark_to_string(unsigned q) { return q == 1 ? "motion" : "car"; }
static long long buf_pts(void *b) { return 0; }
static void *gst_mini_object_make_writable(void *b) { return b; }
static long long now_ns(int c) { return 0; }

#include "../cmotion.c"

static int fails;
static void check(const char *name, int ok) { fails += !ok; printf("%s %s\n", ok ? "PASS" : "FAIL", name); }

static void det(MGate *g, int boxes) { Fake f = {0, boxes}; cur = &f; ProbeInfo i = {&f}; mg_det_probe(0, &i, g); }
static void fire(MGate *g, int boxes) { Fake f = {0, boxes}; cur = &f; ProbeInfo i = {&f}; mg_fire_probe(0, &i, g); }

int main(void) {
    volatile int fire_on = 0;
    MGate *g = cmotion_new();
    cmotion_set_fire(g, (int *)&fire_on);
    for (int k = 0; k < 6; k++) det(g, 0);
    check("fire use case OFF: 6 frames with no box -> quiet (before the fix: never)", g->tracking == 0);

    g = cmotion_new();
    for (int k = 0; k < 20; k++) det(g, 0);
    check("no fire switch given (USECASE_GATES=0, fire always runs) and no fire result yet: stays active (as before)",
          g->tracking == 1);

    fire_on = 1;
    g = cmotion_new();
    cmotion_set_fire(g, (int *)&fire_on);
    for (int k = 0; k < 20; k++) det(g, 0);
    check("fire use case ON, no fire result in the last 1 s: stays active (waits for fire)", g->tracking == 1);
    fire(g, 0);
    for (int k = 0; k < 6; k++) det(g, 0);
    check("fire use case ON, fire checked (nothing) + 6 empty frames: quiet", g->tracking == 0);

    g = cmotion_new();
    cmotion_set_fire(g, (int *)&fire_on);
    fire(g, 0);
    for (int k = 0; k < 5; k++) det(g, 0);
    det(g, 1);
    for (int k = 0; k < 5; k++) det(g, 0);
    check("a box resets the count: 5 empty, 1 box, 5 empty -> still active", g->tracking == 1);

    fire_on = 0;
    g = cmotion_new();
    cmotion_set_fire(g, (int *)&fire_on);
    fire(g, 1);
    check("fire switch off but a fire box arrives anyway (switch just turned off): active", g->tracking == 1);
    /* V9-hos: a fall camera's event process holds the gate active (header slot, CLOCK_MONOTONIC ns) */
    volatile long long hold = 0;
    fire_on = 0;
    g = cmotion_new();
    cmotion_set_fire(g, (int *)&fire_on);
    cmotion_set_hold(g, &hold);
    for (int k = 0; k < 6; k++) det(g, 0);
    check("hold not set: 6 empty frames -> quiet", g->tracking == 0);
    hold = (long long)((mg_now() + 1.0) * 1e9);
    { Fake f = {0, 0}; cur = &f; ProbeInfo i = {&f};
      check("hold set while quiet: the next frame passes the gate (not left for the 5 s sweep)", mg_gate_probe(0, &i, g) == PROBE_OK); }
    for (int k = 0; k < 20; k++) det(g, 0);
    check("hold set: 20 empty frames -> still active", g->tracking == 1);
    hold = (long long)((mg_now() - 1.0) * 1e9);
    for (int k = 0; k < 6; k++) det(g, 0);
    check("hold expired: 6 empty frames -> quiet again", g->tracking == 0);
    printf(fails ? "FAILED %d\n" : "ALL PASS\n", fails);
    return fails != 0;
}
