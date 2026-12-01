
/* ---------------- use-case gates (usecase_gates.py; user decision 2026-12-01) ----------------
   Appended to the COPY of her cgates.c. A buffer probe that drops buffers while *flag == 0, so a camera's optional
   branch (fire, scene tap) does no work when its use case is off; events (caps, segment, EOS) always pass. The flag is
   an int owned by Python (ctypes) and flipped live on a new desired-state revision: no rebuild, no restart. */
#ifndef PROBE_DROP
#define PROBE_DROP 0
#endif
static int gate_probe(void *pad, ProbeInfo *info, void *data) {
    return *(volatile int *)data ? PROBE_OK : PROBE_DROP;
}
void cgate_attach(void *pad, volatile int *flag) { gst_pad_add_probe(pad, PROBE_TYPE_BUFFER, gate_probe, (void *)flag, 0); }
