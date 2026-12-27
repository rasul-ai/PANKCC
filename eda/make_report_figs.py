"""Print-sized versions of the 02_figures.py plots, used by 05_report.py"""
import importlib; from multiprocessing import Process
f = importlib.import_module("02_figures")
if __name__ == "__main__":
    ps = [
        Process(target=f.positives), Process(target=f.negatives),
        Process(target=f.positives, args=(6, 2, (6.6, 5.7), "report_positives", False, 7.5)),
        Process(target=f.negatives, args=(2, 4, (6.6, 3.0), "report_negatives", False, 7.5)),
        Process(target=f.charts, args=(3, 2, (8.4, 9.4), "report_charts", 200))]
    [p.start() for p in ps]; [p.join() for p in ps]; assert not any(p.exitcode for p in ps)
