# Run in the launcher's shell. Only stop the known boot controller after
# the operator has supported both arms and confirmed at an interactive TTY.
controller_state() {
  systemctl show "$1.service" --property=ActiveState --value
}

require_idle_collection_units() {
  local unit state
  for unit in xarm_collect xarm-collect; do
    state=$(controller_state "$unit") || return 1
    case "$state" in
      inactive|failed) ;;
      *) echo "$unit 状态为 $state，请先按该控制器的现场流程结束会话" >&2; return 1 ;;
    esac
  done
}

handoff_boot_controller() {
  local state answer
  require_idle_collection_units || return 1
  state=$(controller_state start_robot) || return 1
  case "$state" in
    inactive|failed) ;;
    active)
      if systemctl --user is-active --quiet l1-pico-teleop.service; then
        echo '原厂服务和数采服务同时在线，请现场核对控制权' >&2
        return 1
      fi
      if [[ ! -t 0 ]]; then
        echo '开机控制器仍在线。请在现场使用交互终端或 ssh -t 运行同一命令。' >&2
        return 1
      fi
      echo '停止开机控制器可能让双臂失去保持力。请关闭头显 Send，可靠承托两臂，并保持承托直至网页接管平稳。'
      read -r -p '现场确认后输入 HANDOFF，其他输入取消：' answer || return 1
      [[ $answer == HANDOFF ]] || { echo '已取消交接'; return 1; }
      sudo systemctl stop start_robot.service || return 1
      ;;
    *) echo "开机控制器当前为 $state，请待其状态稳定后重试" >&2; return 1 ;;
  esac
  require_idle_collection_units || return 1
  state=$(controller_state start_robot) || return 1
  case "$state" in
    inactive|failed) ;;
    *) echo "开机控制器仍为 $state，交接中止" >&2; return 1 ;;
  esac
  if pgrep -f '[/]xarm/ros2_nodes/hardware_node[.]py|[/]xarm collect([[:space:]]|$)' >/dev/null; then
    echo '仍检测到原厂硬件或采集进程，请保持现场承托并核对控制权' >&2
    return 1
  fi
}
