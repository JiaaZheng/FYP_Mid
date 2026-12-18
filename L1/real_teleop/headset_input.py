"""Read PICO poses and buttons in the vendor Python environment."""
import json
import time

import xrobotoolkit_sdk as xr

xr.init()
try:
    while True:
        data = {name: list(getter()) for name, getter in (
            ('head', xr.get_headset_pose), ('left', xr.get_left_controller_pose),
            ('right', xr.get_right_controller_pose))}
        for name in ('left_trigger','right_trigger','left_grip','right_grip'):
            data[name] = float(getattr(xr, 'get_'+name)())
        for name in ('A','B','X','Y'):
            data[name] = bool(getattr(xr, 'get_'+name+'_button')())
        data.update(menu=bool(xr.get_left_menu_button()), stamp=int(xr.get_time_stamp_ns()))
        print('PICO_FRAME '+json.dumps(data), flush=True)
        time.sleep(.04)
finally:
    xr.close()
