"""Independent prefix metadata validation only. Never reads Gaussian state payloads."""
from array import array

class PersistentIntMap:
    def __init__(self, size):
        self.bits = max(1, (max(1, size)-1).bit_length())
        self.left, self.right, self.value = array('q',[0]), array('q',[0]), array('q',[0])
    def get(self, version, key):
        assert 0 <= key < (1 << self.bits)
        for shift in range(self.bits-1,-1,-1):
            version = (self.right if (key >> shift)&1 else self.left)[version]
            if not version: return 0
        return self.value[version]
    def put(self, version, key, value):
        assert 0 <= key < (1 << self.bits) and value > 0
        path=[]
        for shift in range(self.bits-1,-1,-1):
            bit=(key >> shift)&1;path.append((version,bit))
            version=(self.right if bit else self.left)[version]
        self.left.append(0);self.right.append(0);self.value.append(value);node=len(self.value)-1
        for old,bit in reversed(path):
            self.left.append(self.left[old] if bit else node)
            self.right.append(node if bit else self.right[old]);self.value.append(0);node=len(self.value)-1
        return node

class PrefixValidationIndex:
    def __init__(self, kernel):
        self.kernel=kernel
        self.depth={0:0};self.root={};self.previous={};self.up={0:()}
        self.versions={0:0};self.slots={}
        slot_ids={}
        for row in kernel.rows.values():
            slot=(row['node']['source_id'],row['node']['frame_id'])
            if slot not in slot_ids:slot_ids[slot]=len(slot_ids)
        self.root_map=PersistentIntMap(len(kernel.rows));self.slot_map=PersistentIntMap(len(slot_ids))
        records=kernel.db.execute(f'SELECT h,parent,depth,choice,root,previous_root FROM {kernel.prefix}prefixes ORDER BY depth,h')
        for h,parent,depth,choice,stored_root,stored_previous in records:
            if h==0:
                # Original groups treats handle0 as empty without dereferencing it.
                continue
            assert type(h) is int and h>0 and h not in self.depth
            assert type(parent) is int and parent in self.depth
            assert type(depth) is int and depth==self.depth[parent]+1
            i=depth-1;assert type(choice) is int and -1<=choice<i and i in kernel.rows
            root=i if choice==-1 else self.root[self.ancestor(parent,choice+1)]
            previous=self.root_map.get(self.versions[parent],root) or None
            assert stored_root==root and stored_previous==previous
            assert kernel._has_potential(i,choice)
            row=kernel.rows[i];slot=slot_ids[(row['node']['source_id'],row['node']['frame_id'])]
            slot_version=self.slots[previous] if previous is not None else 0
            assert not self.slot_map.get(slot_version,slot),'duplicate source frame in identity'
            self.slots[h]=self.slot_map.put(slot_version,slot,1)
            self.depth[h]=depth;self.root[h]=root;self.previous[h]=previous
            self.versions[h]=self.root_map.put(self.versions[parent],root,h)
            jumps=[parent];level=1
            while jumps[-1] and len(self.up[jumps[-1]])>=level:
                jumps.append(self.up[jumps[-1]][level-1]);level+=1
            self.up[h]=tuple(jumps)
    def ancestor(self,handle,target_depth):
        assert handle in self.depth and 0<target_depth<=self.depth[handle]
        distance=self.depth[handle]-target_depth;level=0
        while distance:
            if distance&1:handle=self.up[handle][level]
            distance>>=1;level+=1
        return handle
    def history(self,handle):
        assert handle in self.previous
        root=self.root[handle];rows=[]
        while handle is not None:
            assert self.root[handle]==root
            rows.append(self.kernel.rows[self.depth[handle]-1]);handle=self.previous[handle]
        rows.reverse();return rows
    def packed_bytes(self):
        return sum(len(a)*a.itemsize for m in (self.root_map,self.slot_map) for a in (m.left,m.right,m.value))
