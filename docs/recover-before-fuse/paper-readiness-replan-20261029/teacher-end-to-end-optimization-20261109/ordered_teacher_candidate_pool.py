"""Unqualified candidate-verification pool; never dispatches an experiment.

The original trajectory parent must retain every assertion and serial state
transition. This module alone is neither a trajectory oracle nor admission.
"""
import atexit
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sqlite3

NUMERIC_SHA='2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
_WORKER=None

def require(ok,message):
    if not ok:raise ValueError(message)

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def identity(path):
    s=Path(path).stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def pinned_module(name,path,expected):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and fingerprint(path)==expected,'pinned worker source')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def initialize_worker(numeric_path,reader_path,reader_sha,database,db_identity,sequence):
    global _WORKER
    database=Path(database)
    require(database.is_file() and not database.is_symlink() and identity(database)==tuple(db_identity),'worker database identity')
    numeric=pinned_module('unmodified_worker_teacher_numeric',numeric_path,NUMERIC_SHA)
    reader=pinned_module('pinned_worker_compact_reader',reader_path,reader_sha)
    db=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
    atexit.register(db.close)
    _WORKER=(numeric,reader,db,database,tuple(db_identity),sequence)

def verify_one(job):
    require(_WORKER is not None,'initialized worker')
    numeric,reader,db,database,db_identity,sequence=_WORKER
    require(identity(database)==db_identity,'database stable before candidate')
    index,record,context,config,job_sha=job
    require(hashlib.sha256(canonical([index,record,context,config])).hexdigest()==job_sha,'candidate input identity')
    refs=set()
    def witness(key):
        row=db.execute('SELECT raw_bytes FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
        require(row is not None,'worker raw witness exists')
        raw=reader.decode(db,key)
        require(len(raw)==row[0] and hashlib.sha256(raw).hexdigest()==key,'worker full raw witness SHA')
        value=json.loads(raw)
        require(numeric.canonical(value)==raw and value['sequence_id']==sequence,'worker canonical same-sequence witness')
        refs.add(key);return value
    result=numeric.verify_candidate(record,context,config,witness)
    expected={record['probe_witness']['before_sha256'],record['probe_witness']['after_sha256']}
    require(refs==expected,'unchanged numeric witness reference coverage')
    require(identity(database)==db_identity,'database stable after candidate')
    return dict(index=index,input_sha256=job_sha,numeric_source_sha256=NUMERIC_SHA,
                witness_refs=sorted(refs),result=result)

class OrderedSelection:
    """Speculate candidate work; expose results only in original record order."""
    def __init__(self,owner,records,context,config):
        require(records and not owner.poisoned and owner.active is None,'one nonempty current selection')
        self.owner=owner;self.records=deepcopy(records);self.jobs={};self.next=0
        self.context,self.config=deepcopy(context),deepcopy(config)
        self.submitted=0
        self.window=max(1,getattr(owner,'submission_window',len(self.records)))
        owner.active=self
        try:
            self.fill_window()
        except BaseException:
            owner.poisoned=True;raise

    def fill_window(self):
        # Each process receives a separately unpickled copy; parent snapshots
        # remain unchanged for the entire selection. No numeric result is reused.
        while self.submitted<len(self.records) and len(self.jobs)<self.window:
            index=self.submitted;record=self.records[index]
            ctx,cfg=self.context,self.config
            digest=hashlib.sha256(canonical([index,record,ctx,cfg])).hexdigest()
            self.jobs[index]=(digest,self.owner.executor.submit(verify_one,(index,record,ctx,cfg,digest)))
            self.submitted+=1

    def __enter__(self):return self

    def result(self,record):
        try:
            index=self.next
            require(self.owner.active is self and not self.owner.poisoned,'active unfailed selection')
            require(index<len(self.records) and canonical(record)==canonical(self.records[index]),'original candidate result order')
            digest,future=self.jobs[index];row=future.result()
            require(set(row)=={'index','input_sha256','numeric_source_sha256','witness_refs','result'},'complete worker result schema')
            require(type(row['index']) is int and row['index']==index and row['input_sha256']==digest,'returned candidate identity')
            require(row['numeric_source_sha256']==NUMERIC_SHA,'original numerical source retained')
            expected=sorted({record['probe_witness']['before_sha256'],record['probe_witness']['after_sha256']})
            require(row['witness_refs']==expected,'complete worker reference coverage')
            self.owner.worker_refs.update(expected);self.next+=1
            del self.jobs[index]
            self.fill_window()
            return row['result']
        except BaseException:
            self.owner.poisoned=True;raise

    def __exit__(self,kind,value,traceback):
        incomplete=self.next!=len(self.records)
        self.owner.active=None
        if kind is not None or incomplete:
            self.owner.poisoned=True
            for _,future in self.jobs.values():
                cancel=getattr(future,'cancel',None)
                if cancel is not None:cancel()
            if kind is None:raise ValueError('unconsumed original candidates')
        return False

class CandidateVerifierPool:
    def __init__(self,numeric_path,reader_path,reader_sha,database,database_sha,sequence,workers):
        require(type(workers) is int and workers in (2,4,8),'explicit qualified pool size candidate')
        require(type(sequence) is str and sequence.isdigit() and len(sequence)==4,'explicit original sequence')
        require(fingerprint(numeric_path)==NUMERIC_SHA and fingerprint(reader_path)==reader_sha,'original worker source identities')
        self.database=Path(database)
        require(self.database.is_file() and not self.database.is_symlink(),'regular admitted database')
        self.database_identity=identity(database)
        require(fingerprint(database)==database_sha,'full independently admitted database SHA')
        require(identity(database)==self.database_identity,'database stable across full admission SHA')
        self.poisoned=False;self.active=None;self.worker_refs=set()
        self.submission_window=2*workers
        self.executor=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize_worker,initargs=(str(numeric_path),str(reader_path),reader_sha,str(database),self.database_identity,sequence))

    def __enter__(self):return self

    def selection(self,records,context,config):
        return OrderedSelection(self,records,context,config)

    def assert_complete_parent_refs(self,parent_refs):
        require(not self.poisoned and self.active is None,'all candidate selections complete')
        require(self.worker_refs<=set(parent_refs),'original parent must retain complete witness reference union')
        require(identity(self.database)==self.database_identity,'database stable after all selections')

    def __exit__(self,kind,value,traceback):
        if kind is not None:self.poisoned=True
        self.executor.shutdown(wait=True)
        return False
