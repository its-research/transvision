"""Fix only synthetic output-directory ownership before Docker bind creation."""
from pathlib import Path

if __name__ == '__main__':
    source = Path(__file__).with_name('qualify_storage_job_dependency_closure_linux_ssh112.py')
    program = source.read_text()
    replacements = {
        "r=Path(__file__).resolve().parent\ncontract=":
            "r=Path(__file__).resolve().parent\n(r/'output').mkdir()\ncontract=",
        "storage-job-dependency-closure-linux-launch-20261015.json":
            "storage-job-dependency-closure-linux-launch-v2-20261015.json",
        "/home/lbin/rbf-storage-job-dependency-closure-controls-20261015":
            "/home/lbin/rbf-storage-job-dependency-closure-controls-v2-20261015",
    }
    for before, after in replacements.items():
        assert program.count(before) == 1
        program = program.replace(before, after)
    exec(compile(program, str(source), 'exec'), {'__name__':'__main__','__file__':str(source)})
