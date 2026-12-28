"""Writes the pictures and the sound to a video file, with ffmpeg."""
import shutil
import subprocess
import tempfile
from pathlib import Path

from .scene import FPS, play
from .sound import Mixer

SCALE = 5           # 384x216 becomes 1920x1080


def ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg") from None


def _run(args):
    r = subprocess.run([ffmpeg(), "-y", "-v", "error", *map(str, args)], capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise RuntimeError("ffmpeg failed: " + r.stderr.strip()[-600:])


def render(scene, output, soften=True, workers=None, progress=None):
    """Makes the mp4. soften: a slight sideways blur, as the video cable of the time gave. progress: function (done, total)."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    w, h, total = scene.width, scene.height, round(scene.duration * FPS)
    look = "scale=%d:%d:flags=neighbor%s,fps=30,format=yuv420p" % (w * SCALE, h * SCALE, ",gblur=sigma=1.5:sigmaV=0.7" if soften else "")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        silent, log = tmp / "video.mp4", tmp / "ffmpeg.txt"
        with open(log, "w+", encoding="utf-8", errors="replace") as err:
            p = subprocess.Popen([ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h), "-r", str(FPS), "-i", "-",
                                  "-vf", look, "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-movflags", "+faststart", str(silent)], stdin=subprocess.PIPE, stderr=err)
            try:
                for i, (_, picture) in enumerate(play(scene, workers=workers)):
                    p.stdin.write(picture.tobytes())
                    if progress:
                        progress(i + 1, total)
                p.stdin.close()
            except BrokenPipeError:
                pass
            except BaseException:
                p.kill()
                p.wait()
                raise
            if p.wait():
                err.seek(0)
                raise RuntimeError("ffmpeg failed: " + err.read()[-600:])
        mixer = Mixer(scene.duration)
        scene.sound(mixer)
        if not mixer.dry.any():
            shutil.move(silent, output)
            return output
        mixer.save(tmp / "sound.wav")
        # the console kept its sounds in 4-bit ADPCM, at 22 kHz or less
        _run(["-i", tmp / "sound.wav", "-ar", 22050, "-c:a", "adpcm_ima_wav", tmp / "small.wav"])
        _run(["-i", silent, "-i", tmp / "small.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "aresample=44100,loudnorm=I=-14:TP=-1.5:LRA=9",
              "-ar", 44100, "-c:a", "aac", "-b:a", "192k", "-t", scene.duration, "-movflags", "+faststart", output])
    return output
