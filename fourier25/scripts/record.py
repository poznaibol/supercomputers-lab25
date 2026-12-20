import codecs
import errno
import fcntl
import json
import os
import pty
import struct
import sys
import termios
import time

width, height = 96, 28
with open("scripts/demo.sh") as script:
    commands = [s.strip() for s in script if s.strip() and not s.startswith("#")]

pid, fd = pty.fork()
if pid == 0:
    fcntl.ioctl(1, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    os.environ.update(TERM="dumb", HISTFILE="/dev/null", PS1=r"\u@\h:\w\n\$ ")
    os.environ.pop("PROMPT_COMMAND", None)
    os.execlp("bash", "bash", "--noprofile", "--norc", "--noediting", "-ei")

with open(sys.argv[1], "w", encoding="utf-8") as cast:
    header = dict(version=2, width=width, height=height, timestamp=int(time.time()))
    print(json.dumps(header), file=cast)
    start = time.monotonic()
    decoder = codecs.getincrementaldecoder("utf-8")()
    tail = ""
    previous = ""
    while True:
        try:
            chunk = os.read(fd, 4096)
        except OSError as exc:
            if exc.errno == errno.EIO:
                break
            raise
        if not chunk:
            break
        text = decoder.decode(chunk)
        event = [round(time.monotonic() - start, 4), "o", text]
        print(json.dumps(event, ensure_ascii=False), file=cast, flush=True)
        print(text, end="", flush=True)
        tail = (tail + text)[-3:]
        if tail == "\n$ ":
            # Следующую команду отправляем только после возврата приглашения Bash.
            delay = 4 if "pth.txt mpi.txt" in previous else 0.65
            time.sleep(delay if commands else 5)
            previous = commands.pop(0) if commands else "exit"
            os.write(fd, (previous + "\n").encode())
            tail = ""
os.close(fd)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
