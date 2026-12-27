"""Optional local SO(3) motion terms for use inside an Agent's differentiable fit.
No pose library or hand topology assumed. Keep contact and support terms active.
"""
def increments(rotations):
    """Relative rotations between observations, and chord converted to 2*sin(angle/2).
    The chord supplies a stable differentiable proxy for small rotation steps.
    Input shape (time,...,3,3). Relative rotations are in parent axes.
    """
    import torch
    if rotations.ndim<3 or rotations.shape[-2:]!=(3,3):raise ValueError('expected sequence of rotation matrices')
    step=rotations[1:]@rotations[:-1].transpose(-1,-2)
    chord=torch.linalg.vector_norm((step-torch.eye(3,dtype=step.dtype,device=step.device)).flatten(-2),dim=-1)/(2.**.5)
    return step,chord
def energy(rotations,dt,*,weight=None,limit_rad_s=None):
    """Separate costs, no baked-in coefficients. Adjacent step weights may be
    zero for cuts, missing data, contact changes or rapid real motion.
    dt is seconds per frame or a vector of positive time differences.
    Outputs squared approximate speed, acceleration, and optional excess
    speed, with the time and joint dimensions retained for custom pooling.
    """
    import torch
    step,chord=increments(rotations)
    delta=torch.as_tensor(dt,device=step.device,dtype=step.dtype)
    if delta.ndim==1:
        if len(delta)!=len(chord):raise ValueError('dt length')
        delta=delta.view(-1,*([1]*(chord.ndim-1)))
    if delta.ndim==0:delta=delta.expand((len(chord),)+((1,)*(chord.ndim-1)))
    if delta.ndim!=chord.ndim or torch.any(delta<=0) or not torch.isfinite(delta).all():raise ValueError('invalid dt')
    w=torch.ones_like(chord)
    if weight is not None:
        a=torch.as_tensor(weight,device=step.device,dtype=step.dtype)
        if a.ndim==1:a=a.reshape(-1,*([1]*(chord.ndim-1)))
        w=w*a
    velocity=(step-torch.eye(3,dtype=step.dtype,device=step.device))/delta[...,None,None]
    middle=(delta[1:]+delta[:-1])*.5
    acceleration=(velocity[1:]-velocity[:-1])/middle[...,None,None]
    speed2=(chord/delta).square()*w
    acceleration2=acceleration.square().sum((-1,-2))*.5*torch.minimum(w[1:],w[:-1])
    excess2=torch.zeros_like(speed2)
    if limit_rad_s is not None:
        cap=torch.as_tensor(limit_rad_s,device=step.device,dtype=step.dtype)
        bound=2*torch.sin((cap*delta).clamp(0,torch.pi)*.5)
        excess2=((chord-bound).clamp_min(0)/delta).square()*w
    return speed2,acceleration2,excess2
