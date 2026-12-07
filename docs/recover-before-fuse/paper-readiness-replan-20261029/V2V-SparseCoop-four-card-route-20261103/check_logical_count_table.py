"""Synthetic exact-arithmetic controls; Linux only, no actual ML execution."""
from fractions import Fraction
from pathlib import Path
import itertools
import json
import platform
import sys
from logical_count_table import LogicalCountTable


def need(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    need(platform.system() == 'Linux', 'no Mac test execution')
    need(len(sys.argv) == 2, 'fresh result path')
    result_path = Path(sys.argv[1])
    need(not result_path.exists(), 'retain previous controls')
    rejected = []
    def reject(label, operation):
        try:
            operation()
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError('accepted invalid protocol: '+label)
    def make(order=range(8)):
        table = LogicalCountTable(3)
        for rank in order:
            table.register_stream(rank % 4, rank // 4, str(rank)*64)
            table.record(rank, 'detection_positive_count', rank+1)
            table.record(rank, 'detection_positive_count', (rank+1)*3)
            table.record(rank, 'denoising_valid_count', 0)
        return table
    table = make()
    reject('unsealed replay', lambda:table.verify_replay(3,0,'0'*64,0,'detection_positive_count',1))
    table.seal()
    # Independently enumerate all eight counts rather than reusing table means.
    counts = (1,2,3,4,5,6,7,8)
    reference = sum(Fraction(x,8) for x in counts)
    for rank in range(8):
        need(table.verify_replay(3,rank,str(rank)*64,0,'detection_positive_count',rank+1)==reference, 'exact full-batch mean')
        need(table.verify_replay(3,rank,str(rank)*64,1,'detection_positive_count',(rank+1)*3)==reference*3, 'ordered decoder calls')
        need(table.denominator(3,rank,str(rank)*64,2,'denoising_valid_count',0)==1, 'original zero clamp')
    for order in (reversed(range(8)), (4,0,5,1,6,2,7,3)):
        other=make(order);other.seal()
        need(other.verify_replay(3,0,'0'*64,0,'detection_positive_count',1)==reference, 'arrival-order invariant')
    reject('changed optimizer step',lambda:table.verify_replay(4,0,'0'*64,0,'detection_positive_count',1))
    reject('source change',lambda:table.verify_replay(3,0,'a'*64,0,'detection_positive_count',1))
    reject('count change',lambda:table.verify_replay(3,0,'0'*64,0,'detection_positive_count',2))
    reject('site change',lambda:table.verify_replay(3,0,'0'*64,0,'denoising_valid_count',1))
    reject('wrong order',lambda:table.verify_replay(3,0,'0'*64,1,'detection_positive_count',1))
    reject('second seal',table.seal)
    reject('post-seal mutation',lambda:table.record(0,'detection_positive_count',1))
    missing=make(range(7));reject('missing logical rank',missing.seal)
    mismatch=make();mismatch.record(7,'detection_positive_count',1);reject('different collective count',mismatch.seal)
    invalid=LogicalCountTable(0);invalid.register_stream(0,0,'0'*64)
    reject('duplicate stream',lambda:invalid.register_stream(0,0,'0'*64))
    reject('bool count',lambda:invalid.record(0,'detection_positive_count',True))
    reject('float count',lambda:invalid.record(0,'detection_positive_count',1.0))
    reject('negative count',lambda:invalid.record(0,'detection_positive_count',-1))
    reject('unknown site',lambda:invalid.record(0,'unverified',1))
    reject('out-of-range physical rank',lambda:LogicalCountTable.logical_rank(4,0))
    reject('extra microstep',lambda:LogicalCountTable.logical_rank(0,2))
    overflow=LogicalCountTable(0)
    for rank in range(8):
        overflow.register_stream(rank%4,rank//4,str(rank)*64)
        overflow.record(rank,'detection_positive_count',2**24)
    reject('unproven integer accumulation',overflow.seal)
    r=dict(exact_full_logical_batch_mean=str(reference),logical_streams=8,physical_rank_target=4,
           collective_calls_per_stream=3,rejections=rejected,all_controls_passed=True,
           synthetic_only=True,real_model_forward_or_optimizer_executed=False,
           actual_SparseCoop_four_card_qualified=False,actual_fp16_or_loss_implementation_qualified=False)
    with result_path.open('x') as stream:json.dump(r,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(controls_passed=True,rejection_count=len(rejected),actual_four_card_qualified=False)))


if __name__ == '__main__':
    main()
