import subprocess
import psutil
import time
import re
import sys
import threading

def get_gpu_memory(pid):
    """
    Get GPU memory usage for a specific PID using nvidia-smi.
    Returns memory in MiB.
    """
    try:
        # Query all compute apps
        result = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            encoding='utf-8'
        )
        for line in result.strip().split('\n'):
            if not line: continue
            parts = line.split(',')
            if len(parts) >= 2:
                p_pid = int(parts[0].strip())
                mem = int(parts[1].strip())
                if p_pid == pid:
                    return mem
    except Exception:
        pass
    return 0

def monitor(proc, stats):
    """
    Monitor the process and update stats with peak usage.
    """
    try:
        p = psutil.Process(proc.pid)
        while proc.poll() is None:
            # RAM
            try:
                # RSS is the Resident Set Size (physical memory)
                ram_bytes = p.memory_info().rss
                ram_gb = ram_bytes / (1024 ** 3)
                if ram_gb > stats['peak_ram']:
                    stats['peak_ram'] = ram_gb
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break

            # GPU
            gpu_mem = get_gpu_memory(proc.pid)
            if gpu_mem > stats['peak_gpu']:
                stats['peak_gpu'] = gpu_mem
            
            time.sleep(0.5)
    except Exception as e:
        print(f"Monitor error: {e}")

def main():
    # Command to run
    cmd = ["python3", "inference/run_omnivla_nusc.py"]
    print(f"Starting command: {' '.join(cmd)}")
    
    start_time = time.time()
    
    # Start subprocess
    # Using Popen to stream output
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    stats = {'peak_ram': 0.0, 'peak_gpu': 0}
    
    # Start monitor thread
    t = threading.Thread(target=monitor, args=(proc, stats))
    t.start()
    
    # Stream output
    try:
        for line in proc.stdout:
            print(line, end='')
    except Exception:
        pass
        
    proc.wait()
    t.join()
    
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*40)
    print("PROFILING RESULTS")
    print("="*40)
    print(f"Duration:     {duration:.2f} seconds")
    print(f"Peak RAM:     {stats['peak_ram']:.2f} GB")
    print(f"Peak GPU Mem: {stats['peak_gpu']} MiB ({stats['peak_gpu']/1024:.2f} GB)")
    print("="*40)

if __name__ == "__main__":
    main()
