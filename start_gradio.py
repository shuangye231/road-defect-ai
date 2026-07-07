import os
import time
import traceback
from pathlib import Path

os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
os.environ['no_proxy'] = 'localhost,127.0.0.1'

from src.ui.gradio_app import APP_CSS, APP_HEAD, APP_JS, APP_THEME, demo

LOG_PATH = Path(__file__).parent / 'outputs' / 'gradio_startup.log'


def log(message):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open('a', encoding='utf-8') as file:
        file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


try:
    log('launch starting')
    demo.launch(
        server_name='127.0.0.1',
        server_port=7860,
        theme=APP_THEME,
        css=APP_CSS,
        js=APP_JS,
        head=APP_HEAD,
        footer_links=[],
        prevent_thread_lock=True,
    )
    log('launch returned; keeping process alive')

    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    log('keyboard interrupt; closing')
    demo.close()
except Exception:
    log(traceback.format_exc())
    raise
