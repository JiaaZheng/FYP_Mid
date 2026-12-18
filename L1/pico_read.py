"""Read the headset SDK on stdin launch. It only outputs samples to stdout."""
import time, json, sys
import xrobotoolkit_sdk as xr
xr.init()
try:
    end=time.monotonic()+1800
    while '--continuous' in sys.argv or time.monotonic()<end:
        f={k:list(getter()) for k,getter in [('head',xr.get_headset_pose),('left',xr.get_left_controller_pose),('right',xr.get_right_controller_pose)]}
        for key in ('left_trigger','right_trigger','left_grip','right_grip'):
            f[key]=float(getattr(xr,'get_'+key)())
        for button in ('A','B','Y'):
            f[button]=bool(getattr(xr,'get_'+button+'_button')())
        f.update(stamp=int(xr.get_time_stamp_ns()),menu=bool(xr.get_left_menu_button()))
        print('PICO_FRAME '+json.dumps(f),flush=True)
        time.sleep(.04)
finally:
    xr.close()
