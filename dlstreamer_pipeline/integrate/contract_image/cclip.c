
/* ---------------- scene clips: compressed-video ring (scene_windows.py; user decision 2026-12-01) ----------------
   Appended to the COPY of her cgates.c. Per camera, a probe on the clip branch of the source bin (parsebin -> tee ->
   clip branch, BEFORE the decoder) copies every compressed access unit (H.264/H.265 as parsed) into a byte ring and
   records it (pts, dts, duration, keyframe, position). cclip_collect copies out the units of [start_pts, end_pts),
   beginning at the last keyframe at or before start_pts, so the engine can remux them into an MP4 without decoding or
   re-encoding. Units whose bytes were overwritten are never returned. */
#define CLIP_UNITS 4096
typedef struct { long long pts, dts, dur, abs; long size; int key; } ClipUnit;
typedef struct { unsigned char *data; long cap; long long total; ClipUnit u[CLIP_UNITS]; long n; int lock; } ClipRing;

static int clip_probe(void *pad, ProbeInfo *info, void *data) {
    ClipRing *r = data;
    void *buffer = info->data;
    extern int gst_buffer_map(void *buffer, void *info, int flags);
    extern void gst_buffer_unmap(void *buffer, void *info);
    struct { void *memory; int flags; unsigned char *data; unsigned long size, maxsize; void *user[4]; void *res[4]; } mi;
    if (!gst_buffer_map(buffer, &mi, 1)) return PROBE_OK;
    long size = (long)mi.size;
    if (size > 0 && size < r->cap / 4) {
        unsigned int bflags = *(unsigned int *)((unsigned char *)buffer + 16);  /* GstMiniObject.flags: type 8 + refcount 4 + lockstate 4 */
        while (__atomic_exchange_n(&r->lock, 1, __ATOMIC_ACQUIRE)) ;
        long pos = (long)(r->total % r->cap);
        long first = size < r->cap - pos ? size : r->cap - pos;
        memcpy(r->data + pos, mi.data, (size_t)first);
        if (first < size) memcpy(r->data, mi.data + first, (size_t)(size - first));
        ClipUnit *u = &r->u[r->n % CLIP_UNITS];
        u->pts = buf_pts(buffer);
        u->dts = *(long long *)((unsigned char *)buffer + 80);   /* GstBuffer.dts */
        u->dur = *(long long *)((unsigned char *)buffer + 88);   /* GstBuffer.duration */
        u->key = !(bflags & (1u << 13));                          /* GST_BUFFER_FLAG_DELTA_UNIT */
        u->abs = r->total; u->size = size;
        r->total += size; r->n++;
        __atomic_store_n(&r->lock, 0, __ATOMIC_RELEASE);
    }
    gst_buffer_unmap(buffer, &mi);
    return PROBE_OK;
}
void *cclip_new(long cap) {
    ClipRing *r = calloc(1, sizeof(ClipRing));
    r->data = malloc((size_t)cap); r->cap = cap;
    return r;
}
void cclip_attach(void *r, void *pad) { gst_pad_add_probe(pad, PROBE_TYPE_BUFFER, clip_probe, r, 0); }
void cclip_reset(void *rv) { ClipRing *r = rv; while (__atomic_exchange_n(&r->lock, 1, __ATOMIC_ACQUIRE)) ; r->n = 0; r->total = 0;
    __atomic_store_n(&r->lock, 0, __ATOMIC_RELEASE); }
/* units of [start, end) from the last keyframe <= start; meta per unit: pts, dts, dur, key, size.
   Returns the unit count, -1 no keyframe at or before start still in the ring, -2 end not reached yet, -3 too big. */
long cclip_collect(void *rv, long long start, long long end, unsigned char *out, long outcap, long long *meta, long maxu) {
    ClipRing *r = rv;
    long got = -1;
    while (__atomic_exchange_n(&r->lock, 1, __ATOMIC_ACQUIRE)) ;
    long lo = r->n > CLIP_UNITS ? r->n - CLIP_UNITS : 0, first = -1, newest = r->n - 1;
    for (long i = lo; i < r->n; i++) {  /* oldest unit whose bytes are still in the ring */
        if (r->total - r->u[i % CLIP_UNITS].abs <= r->cap) { lo = i; break; }
    }
    if (newest < 0 || r->u[newest % CLIP_UNITS].pts < end) { got = -2; goto out; }
    for (long i = lo; i < r->n; i++) {
        ClipUnit *u = &r->u[i % CLIP_UNITS];
        if (u->key && u->pts <= start) first = i;
        if (u->pts > start && first >= 0) break;
    }
    if (first < 0) goto out;
    long used = 0, k = 0;
    for (long i = first; i < r->n && k < maxu; i++) {
        ClipUnit *u = &r->u[i % CLIP_UNITS];
        long long order = u->dts >= 0 ? u->dts : u->pts;
        if (order >= end) break;
        if (used + u->size > outcap) { got = -3; goto out; }
        long pos = (long)(u->abs % r->cap), a = u->size < r->cap - pos ? u->size : r->cap - pos;
        memcpy(out + used, r->data + pos, (size_t)a);
        if (a < u->size) memcpy(out + used + a, r->data, (size_t)(u->size - a));
        used += u->size;
        meta[5 * k] = u->pts; meta[5 * k + 1] = u->dts; meta[5 * k + 2] = u->dur; meta[5 * k + 3] = u->key; meta[5 * k + 4] = u->size;
        k++;
    }
    got = k;
out:
    __atomic_store_n(&r->lock, 0, __ATOMIC_RELEASE);
    return got;
}
