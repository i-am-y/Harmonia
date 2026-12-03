"""Run unchanged Larch FEFF generation outside the caller's stdio/working directory."""
import math
import os
from pathlib import Path
import signal
import subprocess
import sys


def validate_timeout(timeout_seconds):
    if (isinstance(timeout_seconds,bool) or not isinstance(timeout_seconds,(int,float))
            or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=3600):
        raise ValueError('feff_timeout_seconds must be finite, positive and at most 3600')
    return timeout_seconds


def generate(feffinp, folder, timeout_seconds=600., *, engine='feff8l'):
    from .scientific_protocol import ScientificInputError
    validate_timeout(timeout_seconds)
    if engine not in ('feff8l', 'feff6l'):
        raise ValueError('Unsupported FEFF engine')
    work=Path(folder).resolve();input_path=Path(feffinp).resolve()
    if not input_path.is_file() or input_path.parent!=work:
        raise ValueError('FEFF input must be a file in its isolated working directory')
    command=[sys.executable,'-B',str(Path(__file__).resolve()),str(input_path),str(work)]
    if engine == 'feff6l':
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--feff6l',str(input_path),str(work)]
    flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
    process=subprocess.Popen(command,cwd=work,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,creationflags=flags,start_new_session=os.name!='nt')
    timed_out=False
    try:
        output,_=process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out=True
        if os.name=='nt':
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
        else:
            os.killpg(process.pid,signal.SIGKILL)
        output,_=process.communicate()
    log=work/'feff_execution.log';log.write_bytes(output or b'')
    if timed_out or process.returncode!=0 or not list(work.glob('feff[0-9]*.dat')):
        raise ScientificInputError(dict(error='Larch FEFF generation '+('exceeded its time budget' if timed_out else 'failed or generated no paths'),
            error_code='feff_generation_timeout' if timed_out else 'feff_generation_failed',
            stage='feff_generation',retryable=False,fit_ok=False,
            work_directory=str(work),log_file=str(log),returncode=process.returncode,
            feff_engine=engine,
            timeout_seconds=timeout_seconds,
            retry_hints=['Review the input structure, dependency/runtime and retained FEFF log; do not retry the identical request indefinitely.']))
    return dict(execution='isolated_Larch_'+engine,stdin='DEVNULL',log_file=str(log),
        timeout_seconds=timeout_seconds,returncode=process.returncode)


if __name__=='__main__':
    # This worker receives no MCP messages. The fitting engine and FEFF input
    # remain Larch's, including all six native stages and their own log files.
    from larch.xafs import feff8l, feff6l
    worker = feff6l if '--feff6l' in sys.argv else feff8l
    worker(feffinp=sys.argv[-2],folder=sys.argv[-1],verbose=False)
