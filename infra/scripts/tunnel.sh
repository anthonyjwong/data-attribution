#!/bin/sh
# tunnel.sh             forward MLflow (localhost:5050) and ZooKeeper (localhost:2181) until Ctrl-C
# tunnel.sh COMMAND...  the same, only while COMMAND runs; the forwards' output goes to TUNNEL_LOG

CHECK_SECONDS=${CHECK_SECONDS:-30}

log() { echo "tunnel.sh: $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
check_mlflow() { curl -sf -m 10 -o /dev/null http://localhost:5050/health; }
check_zookeeper() { printf srvr | nc -w 10 localhost 2181 2>/dev/null | grep -q "Zookeeper version"; }

forward() {
    check=$1
    shift
    while :; do
        log "kubectl port-forward $*"
        kubectl port-forward "$@" &
        pf=$!
        fails=0
        while kill -0 "$pf" 2>/dev/null; do
            sleep "$CHECK_SECONDS"
            kill -0 "$pf" 2>/dev/null || break
            if $check; then
                fails=0
            else
                fails=$((fails + 1))
                log "port-forward $* did not answer ($check, $fails in a row)"
                if [ "$fails" -ge 2 ]; then
                    log "restarting port-forward $*"
                    kill "$pf" 2>/dev/null
                    sleep 3
                    kill -9 "$pf" 2>/dev/null
                fi
            fi
        done
        wait "$pf"
        log "port-forward $* exited $?; restarting"
        sleep 1
    done
}

open_forwards() {
    # set -m gives each forward its own process group, so stop_forwards ends its kubectl too
    set -m
    forward check_zookeeper service/zk 2181:2181 &
    zk=$!
    forward check_mlflow service/db 5050:5000 &
    db=$!
    set +m
    trap stop_forwards EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
}

stop_forwards() {
    trap - EXIT
    log "stopping the forwards"
    kill -- "-$zk" "-$db" 2>/dev/null
}

if [ $# -eq 0 ]; then
    open_forwards
    wait
    exit
fi

if check_mlflow && check_zookeeper; then
    log "localhost:5050 and localhost:2181 already answer; using the tunnel that is open"
    exec "$@"
fi

TUNNEL_LOG=${TUNNEL_LOG:-out/tunnel.log}
READY_SECONDS=${READY_SECONDS:-60}
mkdir -p "$(dirname "$TUNNEL_LOG")"
log "opening the tunnel for: $*"
log "the forwards' output goes to $TUNNEL_LOG"
open_forwards >>"$TUNNEL_LOG" 2>&1
waited=0
until check_mlflow && check_zookeeper; do
    if [ "$waited" -ge "$READY_SECONDS" ]; then
        log "MLflow and ZooKeeper did not both answer within $READY_SECONDS s; is the server up (make up)? Last lines of $TUNNEL_LOG:"
        tail -n 5 "$TUNNEL_LOG"
        exit 1
    fi
    sleep 2
    waited=$((waited + 2))
done
log "MLflow and ZooKeeper answer; running: $*"
"$@"
status=$?
log "the command exited $status"
exit "$status"
