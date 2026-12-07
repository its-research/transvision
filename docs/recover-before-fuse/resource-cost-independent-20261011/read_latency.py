"""Independent complete-stream latency readback. Does not qualify warmup or resource parity."""
import argparse,hashlib,json,math,pathlib,datetime

def quantile(values,q):
 values=sorted(values);position=(len(values)-1)*q;lo=math.floor(position);hi=math.ceil(position)
 return values[lo]+(values[hi]-values[lo])*(position-lo)

def main():
 p=argparse.ArgumentParser();p.add_argument('--timings',type=pathlib.Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--expected-events',type=int,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
 raw=a.timings.read_bytes();digest=hashlib.sha256(raw).hexdigest()
 if digest!=a.sha256:raise ValueError('timing SHA mismatch')
 rows=json.loads(raw)
 if not isinstance(rows,list) or len(rows)!=a.expected_events or a.expected_events<=0:raise ValueError('complete expected event count required')
 values=[]
 for i,row in enumerate(rows):
  if not isinstance(row,dict) or set(row)!={'event','seconds'} or type(row['event']) is not int or row['event']!=i:raise ValueError('noncontiguous or unexpected timing event')
  s=row['seconds']
  if type(s) not in (int,float) or not math.isfinite(s) or s<0:raise ValueError('invalid latency')
  values.append(float(s))
 out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'timing_sha256':digest,'reader_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'events':len(values),'quantile_method':'linear interpolation at (N-1)*q','p50_seconds':quantile(values,.5),'p95_seconds':quantile(values,.95),'p99_seconds':quantile(values,.99),'maximum_seconds':max(values),'total_seconds':math.fsum(values),'warmup_removed':False,'same_resources_verified':False,'three_resource_repetitions_verified':False,'formal_I_accepted':False}
 with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
 print(json.dumps(out))
if __name__=='__main__':main()
