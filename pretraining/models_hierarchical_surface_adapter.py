
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class HierarchicalSurfaceAdapterConfig:
    token_dim: int = 480
    hidden_dim: int = 256
    surface_emb_dim: int = 48
    family_emb_dim: int = 32
    superfamily_emb_dim: int = 24
    descriptor_emb_dim: int = 64
    descriptor_dim: int = 26
    n_surfaces: int = 26
    n_families: int = 9
    n_superfamilies: int = 3
    n_queries: int = 4
    projection_dim: int = 128
    dropout: float = 0.10
    surface_id_dropout: float = 0.45
    descriptor_dropout: float = 0.08
    route_prior_superfamily: float = 1.25
    route_prior_family: float = 1.75

def masked_mean(x,mask):
    m=mask.to(x.dtype)
    return (x*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp_min(1.0)

class MotifExpert(nn.Module):
    def __init__(self,cfg:HierarchicalSurfaceAdapterConfig,ctx_dim:int):
        super().__init__()
        H=cfg.hidden_dim
        self.cfg=cfg
        self.token_proj=nn.Linear(cfg.token_dim,H)
        self.query_maker=nn.Sequential(nn.Linear(ctx_dim,H),nn.GELU(),nn.Linear(H,cfg.n_queries*H))
        self.gate=nn.Sequential(nn.Linear(H+ctx_dim,H),nn.GELU(),nn.Linear(H,1),nn.Sigmoid())
        self.out=nn.Sequential(nn.Linear(cfg.n_queries*H,H),nn.GELU(),nn.Dropout(cfg.dropout))
    def forward(self,x,mask,ctx):
        B,L,_=x.shape; H=self.cfg.hidden_dim
        h=self.token_proj(x)
        q=self.query_maker(ctx).view(B,self.cfg.n_queries,H)
        scores=torch.einsum("bqh,blh->bql",q,h)/(H**0.5)
        scores=scores.masked_fill(~mask[:,None,:],-1e4)
        attn=torch.softmax(scores,-1)
        g=self.gate(torch.cat([h,ctx[:,None,:].expand(B,L,-1)],-1)).squeeze(-1)
        g=g.masked_fill(~mask,0.0)
        attn=attn*g[:,None,:]
        attn=attn/(attn.sum(-1,keepdim=True)+1e-8)
        pooled=torch.einsum("bql,blh->bqh",attn,h).reshape(B,-1)
        return self.out(pooled),attn,g

class HierarchicalSurfaceMotifAdapter(nn.Module):
    """
    Shared + superfamily + family motif experts.
    Surface descriptors are explicit inputs so downstream surfaces can reuse the adapter
    even when their surface-ID embeddings were not trained.
    """
    def __init__(
        self,
        cfg:HierarchicalSurfaceAdapterConfig,
        descriptor_table:torch.Tensor,
        surface_to_family:Sequence[int],
        surface_to_superfamily:Sequence[int],
    ):
        super().__init__()
        self.cfg=cfg
        self.register_buffer("descriptor_table",descriptor_table.float())
        self.register_buffer("surface_to_family",torch.as_tensor(surface_to_family,dtype=torch.long))
        self.register_buffer("surface_to_superfamily",torch.as_tensor(surface_to_superfamily,dtype=torch.long))

        self.surface_emb=nn.Embedding(cfg.n_surfaces,cfg.surface_emb_dim)
        self.family_emb=nn.Embedding(cfg.n_families,cfg.family_emb_dim)
        self.superfamily_emb=nn.Embedding(cfg.n_superfamilies,cfg.superfamily_emb_dim)
        self.descriptor_encoder=nn.Sequential(
            nn.Linear(cfg.descriptor_dim,cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),nn.GELU(),nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim,cfg.descriptor_emb_dim),nn.LayerNorm(cfg.descriptor_emb_dim)
        )
        ctx_dim=cfg.surface_emb_dim+cfg.family_emb_dim+cfg.superfamily_emb_dim+cfg.descriptor_emb_dim
        self.ctx_dim=ctx_dim

        self.n_experts=1+cfg.n_superfamilies+cfg.n_families
        self.experts=nn.ModuleList([MotifExpert(cfg,ctx_dim) for _ in range(self.n_experts)])
        self.router=nn.Sequential(nn.Linear(ctx_dim,cfg.hidden_dim),nn.GELU(),nn.Linear(cfg.hidden_dim,self.n_experts))

        self.global_proj=nn.Sequential(nn.Linear(cfg.token_dim,cfg.hidden_dim),nn.GELU(),nn.Dropout(cfg.dropout))
        self.tail_proj=nn.Sequential(nn.Linear(2*cfg.token_dim,cfg.hidden_dim),nn.GELU(),nn.Dropout(cfg.dropout))
        self.fusion=nn.Sequential(
            nn.Linear(3*cfg.hidden_dim+ctx_dim,cfg.hidden_dim),nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),nn.Dropout(cfg.dropout),nn.Linear(cfg.hidden_dim,cfg.hidden_dim),nn.GELU()
        )

        self.binder_head=nn.Linear(cfg.hidden_dim,1)
        self.family_head=nn.Linear(cfg.hidden_dim,cfg.n_families)
        self.superfamily_head=nn.Linear(cfg.hidden_dim,cfg.n_superfamilies)
        self.descriptor_reconstruction_head=nn.Linear(cfg.hidden_dim,cfg.descriptor_dim)
        self.pair_proj=nn.Sequential(nn.Linear(cfg.hidden_dim,cfg.projection_dim),nn.GELU(),nn.Linear(cfg.projection_dim,cfg.projection_dim))
        self.surface_proj=nn.Sequential(nn.Linear(ctx_dim,cfg.projection_dim),nn.GELU(),nn.Linear(cfg.projection_dim,cfg.projection_dim))

    def _tail(self,x,mask):
        first=x[:,0]
        last_idx=mask.long().sum(1).clamp_min(1)-1
        bi=torch.arange(x.size(0),device=x.device)
        return torch.cat([first,x[bi,last_idx]],-1)

    def context(self,surface_id,family_id=None,superfamily_id=None,training_dropout=True):
        if family_id is None: family_id=self.surface_to_family[surface_id]
        if superfamily_id is None: superfamily_id=self.surface_to_superfamily[surface_id]
        s=self.surface_emb(surface_id)
        if self.training and training_dropout and self.cfg.surface_id_dropout>0:
            keep=(torch.rand((s.size(0),1),device=s.device)>self.cfg.surface_id_dropout).to(s.dtype)
            s=s*keep
        f=self.family_emb(family_id); sf=self.superfamily_emb(superfamily_id)
        d=self.descriptor_table[surface_id]
        if self.training and training_dropout and self.cfg.descriptor_dropout>0:
            keep=(torch.rand_like(d)>self.cfg.descriptor_dropout).to(d.dtype)
            d=d*keep
        de=self.descriptor_encoder(d)
        return torch.cat([s,f,sf,de],-1),d,family_id,superfamily_id

    def _route_prior(self,family_id,superfamily_id,dtype):
        B=family_id.size(0)
        prior=torch.zeros((B,self.n_experts),device=family_id.device,dtype=dtype)
        # expert 0 is shared; 1..S are superfamily; 1+S.. are family.
        prior.scatter_add_(1,(1+superfamily_id).unsqueeze(1),
                           torch.full((B,1),self.cfg.route_prior_superfamily,device=prior.device,dtype=dtype))
        prior.scatter_add_(1,(1+self.cfg.n_superfamilies+family_id).unsqueeze(1),
                           torch.full((B,1),self.cfg.route_prior_family,device=prior.device,dtype=dtype))
        return prior

    def encode(self,x,mask,surface_id,family_id=None,superfamily_id=None):
        ctx,desc,fid,sfid=self.context(surface_id,family_id,superfamily_id)
        gp=self.global_proj(masked_mean(x,mask))
        tp=self.tail_proj(self._tail(x,mask))
        logits=self.router(ctx)+self._route_prior(fid,sfid,ctx.dtype)
        route=torch.softmax(logits,-1)
        exouts=[]; attns=[]
        for ex in self.experts:
            o,a,_=ex(x,mask,ctx); exouts.append(o); attns.append(a)
        estack=torch.stack(exouts,1)
        routed=torch.einsum("be,beh->bh",route,estack)
        fused=self.fusion(torch.cat([gp,tp,routed,ctx],-1))
        pair_z=F.normalize(self.pair_proj(fused),dim=-1)
        surface_z=F.normalize(self.surface_proj(ctx),dim=-1)
        return {
            "fused":fused,"pair_z":pair_z,"surface_z":surface_z,
            "route":route,"route_logits":logits,"expert_outputs":estack,
            "expert_attn":attns,"descriptor_target":desc,
            "family_id":fid,"superfamily_id":sfid
        }

    def forward(self,x,mask,surface_id,family_id=None,superfamily_id=None):
        out=self.encode(x,mask,surface_id,family_id,superfamily_id)
        out["logit"]=self.binder_head(out["fused"]).squeeze(-1)
        out["family_logits"]=self.family_head(out["fused"])
        out["superfamily_logits"]=self.superfamily_head(out["fused"])
        out["descriptor_reconstruction"]=self.descriptor_reconstruction_head(out["fused"])
        return out

    def all_surface_vectors(self,device=None):
        if device is None: device=next(self.parameters()).device
        sid=torch.arange(self.cfg.n_surfaces,device=device)
        ctx,_,_,_=self.context(sid,training_dropout=False)
        return F.normalize(self.surface_proj(ctx),dim=-1)

def expert_orthogonality_loss(expert_outputs):
    if expert_outputs.ndim!=3 or expert_outputs.size(1)<=1:
        return expert_outputs.new_tensor(0.0)
    z=F.normalize(expert_outputs,dim=-1)
    sim=torch.einsum("beh,bfh->bef",z,z)
    eye=torch.eye(sim.size(1),device=sim.device,dtype=sim.dtype)[None]
    return ((sim-eye)*(1-eye)).pow(2).mean()

def route_entropy_floor_loss(route,floor=1.25):
    ent=-(route.clamp_min(1e-8)*route.clamp_min(1e-8).log()).sum(-1).mean()
    return F.relu(route.new_tensor(floor)-ent),ent
