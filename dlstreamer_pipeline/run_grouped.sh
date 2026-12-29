#!/bin/bash
# Grouped DL Streamer cascade.
#
# Unlike run_cascade.sh, which puts one gvadetect element in every camera branch
# and shares its model-instance-id, this graph groups decoded frames with
# gvastreammux, performs one batch inference per group, then restores individual
# camera branches with gvastreamdemux.
#
#   run_grouped.sh STREAMS SECS [det|track|scrfd|faces]
#
# Required invariant: STREAMS must be divisible by GROUP_SIZE and DET_BATCH must
# equal GROUP_SIZE. Use a dynamic-batch model, or a static model built for that
# exact batch. The batch-1 vehicle_v11_static.xml used by run_cascade.sh is not a
# valid grouped model.

N=${1:-8}; SECS=${2:-120}; MODE=${3:-faces}
GROUP_SIZE=${GROUP_SIZE:-4}; DET_BATCH=${DET_BATCH:-$GROUP_SIZE}
SHARE_NPU=${SHARE_NPU:-1}; DET_SHARED=${DET_SHARED:-1}
H=${DLS_WORK_ROOT:-$HOME/chandana_optimization}; C=${DLS_PIPELINE_DIR:-$H/cascade}

case $N:$GROUP_SIZE:$DET_BATCH in
  *[!0-9:]*|:*|*::*) echo "STREAMS, GROUP_SIZE and DET_BATCH must be positive integers" >&2; exit 2 ;;
esac
[ "$N" -gt 0 ] && [ "$GROUP_SIZE" -gt 1 ] && [ "$DET_BATCH" -gt 1 ] || {
  echo "STREAMS must be positive; GROUP_SIZE and DET_BATCH must be greater than one" >&2
  exit 2
}
[ $((N % GROUP_SIZE)) -eq 0 ] || {
  echo "STREAMS ($N) must be divisible by GROUP_SIZE ($GROUP_SIZE)" >&2
  exit 2
}
[ "$DET_BATCH" -eq "$GROUP_SIZE" ] || {
  echo "DET_BATCH ($DET_BATCH) must equal GROUP_SIZE ($GROUP_SIZE) for one batch per mux group" >&2
  exit 2
}
case $MODE in det|track|scrfd|faces) ;; *) echo "mode must be det, track, scrfd or faces" >&2; exit 2 ;; esac

DLS_ENV=${DLS_ENV:-/opt/intel/dlstreamer/scripts/setup_dls_env.sh}
if [ -f "$DLS_ENV" ]; then
  source "$DLS_ENV" >/dev/null 2>&1
elif [ -z "${PRINT_ONLY:-}" ]; then
  echo "DL Streamer environment not found: $DLS_ENV" >&2
  exit 1
fi

DET=${DET_MODEL:-$H/sentry_cv/models/traffic-v11/vehicle_yolo26n_fp16_dynamic.xml}
DET_PROC=${DET_PROC_FILE:-$C/v11_model_proc.json}
FIRE=${FIRE_MODEL:-$H/sentinel_img13/rootfs/models/traffic/openvino/smoke_fire.xml}
FIRE_PROC=${FIRE_PROC_FILE:-$C/fire_rgb_model_proc.json}
CAP=${CAP:-10}; DET_WIDTH=${DET_WIDTH:-640}; DET_HEIGHT=${DET_HEIGHT:-640}
MUX_SYNC_MODE=${MUX_SYNC_MODE:-pipeline}
MUX_MAX_WAIT_NS=${MUX_MAX_WAIT_NS:-40000000}
MUX_PTS_TOLERANCE_NS=${MUX_PTS_TOLERANCE_NS:-100000000}
MUX_MAX_QUEUE=${MUX_MAX_QUEUE:-2}

SDEV=${SCRFD_DEV:-${FACE_DEV:-NPU}}; ADEV=${ADA_DEV:-${FACE_DEV:-NPU}}
opts() {
  [ "$1" = GPU ] && echo "pre-process-backend=va-surface-sharing ${NIREQ:+nireq=$NIREQ}" \
                    || echo "${PRE:+pre-process-backend=$PRE} ${NIREQ:+nireq=$NIREQ}"
}
SOPTS=$(opts "$SDEV"); AOPTS=$(opts "$ADEV")
Q="queue${QMAX:+ max-size-buffers=$QMAX max-size-bytes=0 max-size-time=0}"
[ -n "${ADA_CFG:-}" ] && AOPTS="$AOPTS ie-config=$ADA_CFG"

# Define every group-level mux -> detector -> demux chain first. All groups use
# the same shape. DET_SHARED=1 also shares one compiled model/request pool across
# group detector elements; DET_SHARED=0 creates one detector instance per group.
P=""
GROUP_COUNT=$((N / GROUP_SIZE))
for ((g = 0; g < GROUP_COUNT; g++)); do
  [ "$DET_SHARED" = 1 ] && did=det-grouped-shared || did=det-group-$g
  P+=" gvastreammux name=pmux$g sync-mode=$MUX_SYNC_MODE max-wait-time=$MUX_MAX_WAIT_NS"
  P+=" pts-tolerance=$MUX_PTS_TOLERANCE_NS max-queue-size=$MUX_MAX_QUEUE"
  P+=" ! queue max-size-buffers=$((GROUP_SIZE * 2)) leaky=downstream"
  P+=" ! gvadetect model=$DET model-proc=$DET_PROC device=GPU pre-process-backend=va-surface-sharing"
  P+=" model-instance-id=$did batch-size=$DET_BATCH nireq=${DET_NIREQ:-6} threshold=0.3"
  P+=" ! queue max-size-buffers=$((GROUP_SIZE * 2)) leaky=downstream"
  P+=" ! gvastreamdemux name=pdemux$g"
done

for ((i = 0; i < N; i++)); do
  g=$((i / GROUP_SIZE)); pad=$((i % GROUP_SIZE))
  cam=cam$(printf %02d $((i % 10 + 1)))
  [ -n "${LAST_CAM:-}" ] && [ "$i" -eq $((N - 1)) ] && cam=$LAST_CAM
  [ "$SHARE_NPU" = 1 ] && npu=shared || npu=$i

  # Decode remains stateful per camera. Frames are rate-limited, letterboxed and
  # normalized to identical VAMemory caps before they enter the group mux.
  P+=" urisourcebin uri=rtsp://127.0.0.1:8654/$cam ! decodebin3 ! vapostproc"
  P+=" ! video/x-raw(memory:VAMemory),format=NV12"
  P+=" ! videorate drop-only=true ! video/x-raw(memory:VAMemory),framerate=$CAP/1"
  P+=" ! tee name=t$i"
  P+=" t$i. ! queue leaky=downstream max-size-buffers=2"
  P+=" ! vapostproc add-borders=true scale-method=fast"
  P+=" ! video/x-raw(memory:VAMemory),format=NV12,width=$DET_WIDTH,height=$DET_HEIGHT,framerate=$CAP/1"
  P+=" ! pmux$g.sink_$pad"

  # After group inference, return to a per-camera metadata path. Tracking must be
  # after demux so each tracker owns only one stream's state.
  FB=""
  P+=" pdemux$g.src_$pad ! queue leaky=downstream max-size-buffers=4"
  [ "$MODE" != det ] && P+=" ! gvatrack tracking-type=zero-term-imageless ! $Q"

  if [ "${SEC:-0}" = 1 ]; then
    P+=" ! tee name=s$i ! $Q"
    FB+=" s$i. ! queue leaky=downstream max-size-buffers=2 ! videorate drop-only=true max-rate=1"
    FB+=" ! gvapython module=$C/secondary_branch.py class=Stash function=process kwarg={\"key\":$i}"
    FB+=" ! vapostproc ! video/x-raw,format=BGRx,width=640,height=360"
    FB+=" ! gvapython module=$C/secondary_branch.py class=Secondary function=process kwarg={\"key\":$i}"
    FB+=" ! fakesink sync=false async=false"
  fi

  if [ "$MODE" = scrfd ] || [ "$MODE" = faces ]; then
    if [ "${FDET:-top1}" = top1 ]; then
      [ "${ALIGN:-0}" = 1 ] && fmodel=scrfd_top1x_u8.xml || fmodel=scrfd_top1_u8.xml
      [ -n "${FPRE:-}" ] && SOPTS_I="pre-process-backend=$FPRE ${NIREQ:+nireq=$NIREQ}" || SOPTS_I="$SOPTS"
      P+=" ! gvadetect model=$C/models/$fmodel model-proc=$C/scrfd_top1_proc.json device=$SDEV $SOPTS_I"
      P+=" inference-region=roi-list object-class=person inference-interval=${FINT:-3}"
      P+=" threshold=${FTH:-0.55} model-instance-id=scrfd1-$npu ! $Q"
      [ -n "${FACE_REID:-}" ] && P+=" ! gvatrack tracking-type=zero-term-imageless ! $Q"
    else
      P+=" ! gvainference model=$C/models/scrfd_500m_320_u8.xml model-proc=$C/scrfd_proc.json"
      P+=" device=$SDEV $SOPTS inference-region=roi-list object-class=person inference-interval=3"
      P+=" model-instance-id=scrfd-$npu ! queue"
      [ "${DECODE:-1}" = 1 ] && P+=" ! gvapython module=$C/cascade_faces.py function=decode"
    fi
  fi

  [ "${ALIGN:-0}" = 1 ] && emodel=face_align_u8.xml || emodel=adaface_u8.xml
  [ "$MODE" = faces ] && P+=" ! gvaclassify model=$C/models/$emodel device=$ADEV $AOPTS object-class=face ${FACE_REID:+reclassify-interval=$FACE_REID} model-instance-id=ada-$npu ! $Q"
  [ "${COUNT:-1}" = 1 ] && { [ "$MODE" = scrfd ] || [ "$MODE" = faces ]; } \
    && P+=" ! gvapython module=$C/cascade_faces.py function=count"
  P+=" ! gvafpscounter interval=10 ! fakesink sync=false async=false"

  if [ -n "${FIRE_DEV:-}" ]; then
    [ "${FIRE_SCALE:-0}" = 1 ] && fsz=",width=320,height=320" && fvp="vapostproc add-borders=true" \
                                  || { fsz=""; fvp="vapostproc"; }
    FB+=" t$i. ! queue leaky=downstream max-size-buffers=2 ! videorate drop-only=true max-rate=${FIRE_FPS:-1}"
    FB+=" ! $fvp ! video/x-raw,format=BGRx$fsz ! videoconvert ! video/x-raw,format=BGR"
    FB+=" ! gvadetect model=$FIRE model-proc=$FIRE_PROC device=$FIRE_DEV pre-process-backend=opencv"
    FB+=" threshold=0.35 model-instance-id=fire-$npu ${FIRE_COUNT:+! gvafpscounter interval=10}"
    FB+=" ! fakesink sync=false async=false"
  fi
  P+="$FB"
done

if [ -n "${PRINT_ONLY:-}" ]; then
  echo "# streams=$N groups=$GROUP_COUNT group-size=$GROUP_SIZE detector-batch=$DET_BATCH"
  echo "gst-launch-1.0 -e $P"
  exit 0
fi

NAME=${MODE}_s${N}_group${GROUP_SIZE}_batch${DET_BATCH}$([ "$SHARE_NPU" = 1 ] || echo _own)${TAG:+_$TAG}
mkdir -p "$C/runs"; LOG=$C/runs/$NAME.log
echo "   $NAME: $N streams, $GROUP_COUNT groups x $GROUP_SIZE, $SECS s -> $LOG"

NPU_BUSY=/sys/class/accel/accel0/device/npu_busy_time_us
npu0=$(cat "$NPU_BUSY" 2>/dev/null || echo 0)
( sleep $((SECS - 5)); ps -C gst-launch-1.0 -o pcpu= | head -1 > "$LOG.cpu"; cat "$NPU_BUSY" > "$LOG.npu" 2>/dev/null ) &
( sleep $((SECS / 2)); a=($(head -1 /proc/stat)); sleep 10; b=($(head -1 /proc/stat))
  idle=$(( (b[4] + b[5]) - (a[4] + a[5]) )); tot=0
  for k in 1 2 3 4 5 6 7 8; do tot=$(( tot + b[k] - a[k] )); done
  rss=$(ps -C gst-launch-1.0 -o rss= | head -1)
  echo "system CPU $(( 100 * (tot - idle) / tot ))% | RAM used $(free -m | awk '/Mem:/ {printf \"%.1f GB of %.1f GB\", $3/1024, $2/1024}') | pipeline memory $(( ${rss:-0} / 1024 )) MB" > "$LOG.sys" ) &
( sleep $((SECS / 2 - 10)); pid=$(pgrep -n -x gst-launch-1.0)
  [ -n "$pid" ] && python3 "$C/gpu_busy.py" "$pid" 20 > "$LOG.gpu" 2>&1 \
                 || echo "not measured (pipeline had stopped)" > "$LOG.gpu" ) &

[ "${TRACE:-0}" = 1 ] && export GST_TRACERS="latency(flags=element)" GST_DEBUG="GST_TRACER:7"
t0=$(date +%s)
timeout -s INT -k 15 "$SECS" gst-launch-1.0 -e $P > "$LOG" 2>&1
ran=$(( $(date +%s) - t0 ))
wait

cpu=$(tr -d ' ' < "$LOG.cpu" 2>/dev/null); npu1=$(cat "$LOG.npu" 2>/dev/null || echo "$npu0")
npu=$(( (npu1 - npu0) / ((SECS - 5) * 10000) ))
vals=$(grep -o "FpsCounter(average[^)]*): total=[0-9.]*" "$LOG" | sed 's/.*total=//' | head -n -3)
n=$(echo "$vals" | grep -c .)
fps=$([ "$n" -ge 4 ] && echo "$vals" | tail -n $((n - n / 2)) | sort -n \
  | awk '{v[NR] = $1} END {printf "%.1f", v[int((NR + 1) / 2)]}' || echo none)
faces=$(grep "^cascade:" "$LOG" | tail -n +4 | awk '{f += $7; e += $9; p += $5; n++}
  END {if (n) printf "people %.1f/s, faces %.1f/s, embeddings %.1f/s", p / n, f / n, e / n}')
streams=$(grep -a "FpsCounter(average" "$LOG" | tail -1 | grep -o "([0-9., ]*)" | tail -1 | tr -d '()')
capped=$(echo "$streams" | tr ',' '\n' | awk -v c="$CAP" '{if ($1 > c) $1 = c; s += $1; n++} END {if (n) printf "%.1f", s}')
echo "   RESULT $NAME: total $fps fps, capped at $CAP/stream ${capped:-?} (max primary $((N * CAP))) | CPU ${cpu:-?}% (of 1600) NPU ${npu}% ${faces:+| $faces}"
echo "   pipeline ran $ran s of $SECS s"
echo "   GPU engines: $(cat "$LOG.gpu" 2>/dev/null)"
echo "   $(cat "$LOG.sys" 2>/dev/null)"
[ "${TRACE:-0}" = 1 ] && python3 "$C/trace_summary.py" "$LOG"
[ "${SEC:-0}" = 1 ] && python3 "$C/sec_summary.py" "$LOG"
echo "   per stream (whole run): ${streams:-?}"
grep -iE "error|critical|failed" "$LOG" | grep -v "^cascade" | sort | uniq -c | head -5
[ "$fps" = none ] && { echo "   last log lines:"; tail -4 "$LOG" | cut -c1-200; }
