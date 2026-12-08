"""Stage and fresh-process measurements without changing method budgets."""
from contextlib import contextmanager
from pathlib import Path
import os,signal,subprocess,threading,time


def tree_rss_bytes(pid,*,proc=Path('/proc'),page_size=None):
    if type(pid) is not int or pid<=0:raise ValueError('One actual owned root process ID required')
    page_size=os.sysconf('SC_PAGE_SIZE') if page_size is None else page_size
    if type(page_size) is not int or page_size<=0:raise ValueError('Positive native page size required')
    pending=[pid];seen=set();total=0
    while pending:
        current=pending.pop()
        if current in seen:continue
        seen.add(current);folder=Path(proc)/str(current)
        try:
            resident=int((folder/'statm').read_text().split()[1])
            children=[]
            for task in (folder/'task').iterdir():
                try:children.extend((task/'children').read_text().split())
                except OSError:continue
        except (OSError,IndexError,ValueError):continue
        if resident<0:raise ValueError('Resident page count cannot be negative')
        total+=resident*page_size;pending.extend(int(x) for x in children)
    return total


class TreeSampler:
    def __init__(self,pid,*,interval=.02,read=tree_rss_bytes):
        if not .005<=interval<=1:raise ValueError('Explicit finite sampling interval required')
        self.pid,self.interval,self.read=pid,interval,read
        self.peak=0;self.samples=0;self.error=None;self.event=threading.Event();self.thread=None

    def sample(self):
        try:self.peak=max(self.peak,int(self.read(self.pid)));self.samples+=1
        except (OSError,ValueError,RuntimeError) as exc:self.error=type(exc).__name__+': '+str(exc)

    def start(self):
        self.sample()
        def loop():
            while not self.event.wait(self.interval):self.sample()
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start();return self

    def stop(self):
        self.event.set()
        if self.thread is not None:self.thread.join()
        self.sample()
        return {'sampled_process_tree_peak_RSS_bytes':self.peak if self.error is None else None,
            'process_tree_RSS_sample_count':self.samples,'sampling_interval_seconds':self.interval,
            'shared_pages_may_be_counted_repeatedly':True,'between_sample_peaks_may_be_missed':True,
            'sampler_error':self.error}


class StageRecorder:
    def __init__(self,*,cuda=None,clock=time.perf_counter,sampler_factory=TreeSampler):
        self.cuda,self.clock,self.sampler_factory=cuda,clock,sampler_factory;self.records=[];self.active=False

    @contextmanager
    def stage(self,name):
        if not isinstance(name,str) or not name or self.active:raise ValueError('One nonnested named stage required')
        self.active=True;monitor=None;started=None;failure=None
        try:
            if self.cuda is not None:self.cuda.synchronize();self.cuda.reset_peak_memory_stats()
            if self.sampler_factory is not None:monitor=self.sampler_factory(os.getpid()).start()
            started=self.clock()
            yield
        except BaseException as exc:failure=type(exc).__name__+': '+str(exc);raise
        finally:
            try:
                tail_error=None;allocated=reserved=0
                if self.cuda is not None:
                    try:
                        self.cuda.synchronize()
                        allocated=int(self.cuda.max_memory_allocated());reserved=int(self.cuda.max_memory_reserved())
                    except BaseException as exc:tail_error=exc;allocated=reserved=None
                seconds=self.clock()-started if started is not None else None
                resources=monitor.stop() if monitor is not None else {}
                self.records.append({'stage':name,'wall_seconds':seconds,'complete':failure is None and tail_error is None and started is not None,
                    'error':failure or (type(tail_error).__name__+': '+str(tail_error) if tail_error else None),**resources,
                    'peak_cuda_allocated_bytes':allocated,'peak_cuda_reserved_bytes':reserved,
                    'cuda_synchronized_at_boundaries':self.cuda is not None})
                if failure is None and tail_error is not None:raise tail_error
            finally:self.active=False


def measure_process(argv,*,stdout,stderr,timeout,env=None,cwd=None,sampler_factory=TreeSampler):
    if (not isinstance(argv,(list,tuple)) or not argv or any(not isinstance(x,str) or not x for x in argv)
            or isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not 0<timeout<86400):
        raise ValueError('Literal argument vector and finite positive owned-process timeout required')
    started=time.perf_counter();timed_out=False
    with Path(stdout).open('xb') as out,Path(stderr).open('xb') as err:
        child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,env=env,cwd=cwd,
            start_new_session=(os.name=='posix'))
        sampler=None
        try:
            if sampler_factory is not None:sampler=sampler_factory(child.pid).start()
            try:code=child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out=True
                if os.name=='posix':
                    try:
                        if os.getpgid(child.pid)!=child.pid:raise RuntimeError('Owned process group identity changed')
                        os.killpg(child.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                else:child.kill()
                code=child.wait()
        finally:
            if child.poll() is None:
                if os.name=='posix':os.killpg(child.pid,signal.SIGKILL)
                else:child.kill()
                child.wait()
            resources=sampler.stop() if sampler is not None else {}
    return {'wall_seconds_including_process_startup':time.perf_counter()-started,
        'exit_code':code,'timed_out':timed_out,'complete':not timed_out and code==0,
        'failed_process_treated_as_fast_success':False,**resources}
