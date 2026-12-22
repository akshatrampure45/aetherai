import sys, os, webbrowser, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uvicorn
threading.Timer(4, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000)
