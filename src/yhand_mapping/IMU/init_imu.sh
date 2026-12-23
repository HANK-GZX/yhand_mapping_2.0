#!/usr/bin/env bash
# Explicit setup only. Temporary per-user serial ACLs. No persistent module install, Flash, or ROS.
set -eu
if (( EUID == 0 )); then
    echo '请用普通用户运行 init_imu.sh，脚本会在需要时自行调用 sudo。' >&2
    exit 1
fi
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

build_and_load() (
    set -eu
    kernel="$(uname -r)"
    build="$(mktemp -d)"
    trap 'rm -rf -- "$build"' EXIT
    cp -- "$here/driver/ch9344.c" "$here/driver/ch9344.h" "$build/"
    cd -- "$build"
    sha256sum -c <<'HASHES'
7c6fd1e2892ea5ddb50e54c11b8a116bfa60dd625907241b1e4f7f8f649f49b3  ch9344.c
5255ffebfd52be7d70dd0a63997bbaa671a92ad456ebaac2ea0a4d928f0e2663  ch9344.h
HASHES
    printf 'obj-m := ch9344.o\n' > Makefile
    make -j1 -C "/lib/modules/$kernel/build" M="$build" CC="${CH9344_CC:-gcc-12}" modules
    test "$(modinfo -F name ./ch9344.ko)" = ch9344
    vermagic="$(modinfo -F vermagic ./ch9344.ko)"
    test "${vermagic%% *}" = "$kernel"
    sudo insmod "$build/ch9344.ko"
)

if [[ ! -d /sys/module/ch9344 && ! -c /dev/ttyCH9344USB0 && ! -c /dev/ttyCH9344USB1 && ! -c /dev/ttyCH9344USB2 ]]; then
    set +e
    build_and_load
    status=$?
    set -e
    if [[ "$status" != 0 ]]; then
        echo '警告：驱动未加载。未就绪的 IMU 通道将留空。' >&2
    else
        udevadm settle --timeout=5 || true
    fi
fi
# Only grant access to existing, non-symlink CH9344 ports that need it.
need_acl=()
for port in /dev/ttyCH9344USB{0,1,2}; do
    if [[ -c "$port" && ! -L "$port" && ( ! -r "$port" || ! -w "$port" ) ]]; then
        need_acl+=("$port")
    fi
done
acl_status=0
if (( ${#need_acl[@]} )); then
    if ! sudo setfacl -m "u:${EUID}:rw" -- "${need_acl[@]}"; then
        echo "警告：串口授权失败，请检查 sudo 权限及 setfacl 是否可用。仍将尝试初始化可用通道。" >&2
        acl_status=1
    fi
fi

cd -- "$here/.."
python3 -B -m IMU.initialize
exit "$acl_status"
