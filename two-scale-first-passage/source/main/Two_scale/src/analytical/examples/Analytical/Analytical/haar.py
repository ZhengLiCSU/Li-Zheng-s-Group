"""Single-channel Haar network, analytical response and quadrature."""
import math
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import ndtr
from scipy.stats import norm

class HaarMixingBlock(nn.Module):
    """A differentiable multiresolution Haar mixing block."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.local = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.approx = nn.Conv1d(channels, channels, kernel_size=1)
        self.detail = nn.Conv1d(channels, channels, kernel_size=1)
        self.gate = nn.Conv1d(channels, channels, kernel_size=1)
        groups = next(g for g in range(min(8, channels), 0, -1) if channels % g == 0)
        self.norm = nn.GroupNorm(groups, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t = x.shape
        pad = t % 2
        xp = F.pad(x, (0, pad), mode="replicate") if pad else x
        even, odd = xp[:, :, 0::2], xp[:, :, 1::2]
        approx = (even + odd) / 2.0**0.5
        detail = (even - odd) / 2.0**0.5
        approx = F.interpolate(self.approx(approx), size=t, mode="linear", align_corners=False)
        detail = F.interpolate(self.detail(detail), size=t, mode="linear", align_corners=False)
        wave = approx + detail
        gate = torch.sigmoid(self.gate(x))
        y = self.local(x) + gate * wave
        return x + self.dropout(F.gelu(self.norm(y)))

@dataclass(frozen=True)
class TemporalConfig:
    hidden: int = 24
    blocks: int = 3
    global_bins: int = 8
    members: int = 3
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = .002
    prefix_weight: float = .2
    increment_weight: float = .05
    boundary_boost: float = 4.
    boundary_band: float = .15
    score_temperature: float = .05

    def __post_init__(self):
        for name in ('hidden', 'blocks', 'global_bins', 'members', 'epochs', 'batch_size'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'invalid {name}')
        for name in ('learning_rate', 'boundary_band', 'score_temperature'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'invalid {name}')
        for name in ('prefix_weight', 'increment_weight', 'boundary_boost'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'invalid {name}')


class TemporalResidualOperator(nn.Module):
    def __init__(self, n_params, n_forcing, n_modes, config=TemporalConfig()):
        super().__init__()
        if min(n_params, n_forcing, n_modes) < 1:
            raise ValueError('channel counts must be positive')
        self.n_params, self.n_forcing, self.n_modes = n_params, n_forcing, n_modes
        self.config = config
        width = n_params + n_forcing + n_modes + 1  # explicit normalized time
        self.lift = nn.Conv1d(width, config.hidden, 1)
        self.context = nn.Sequential(nn.Linear(width * config.global_bins, config.hidden),
                                     nn.GELU(), nn.Linear(config.hidden, config.hidden))
        self.blocks = nn.Sequential(*[HaarMixingBlock(config.hidden, dropout=0.)
                                      for _ in range(config.blocks)])
        self.head = nn.Conv1d(config.hidden, n_modes, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        for name, shape, initial in (
            ('param_mean', (1, n_params), 0.), ('param_scale', (1, n_params), 1.),
            ('force_mean', (1, n_forcing, 1), 0.), ('force_scale', (1, n_forcing, 1), 1.),
            ('low_mean', (1, n_modes, 1), 0.), ('low_scale', (1, n_modes, 1), 1.),
            ('residual_scale', (1, n_modes, 1), 1.)):
            self.register_buffer(name, torch.full(shape, initial))

    def forward(self, forcing, params, low_margin, time):
        n, m, t = low_margin.shape
        if (m != self.n_modes or forcing.shape != (n, self.n_forcing, t)
                or params.shape != (n, self.n_params) or time.shape != (t,)):
            raise ValueError('incompatible temporal input channels')
        tau = 2 * (time - time[0]) / (time[-1] - time[0]) - 1
        x = torch.cat(((forcing-self.force_mean)/self.force_scale,
                       ((params-self.param_mean)/self.param_scale)[:, :, None].expand(-1, -1, t),
                       (low_margin-self.low_mean)/self.low_scale,
                       tau[None, None, :].expand(n, 1, -1)), dim=1)
        global_x = nn.functional.adaptive_avg_pool1d(x, self.config.global_bins).flatten(1)
        hidden = nn.functional.gelu(self.lift(x) + self.context(global_x)[:, :, None])
        return low_margin + self.residual_scale * self.head(self.blocks(hidden))

class SignedMultirateTemporalOperator(TemporalResidualOperator):
    def __init__(self, n_params=2, n_forcing=1, n_modes=1, config=None, stride=4):
        if type(stride) is not int or stride != 4:
            raise ValueError('neural stride must be 4')
        if config is None:
            config = TemporalConfig(hidden=12, blocks=2, members=1, epochs=24, batch_size=128)
        if (config.hidden, config.blocks, config.members, config.global_bins) != (12, 2, 1, 8):
            raise ValueError('fixed compact one-member Haar backbone required')
        super().__init__(n_params, n_forcing, n_modes, config)
        self.stride = stride

    def signed_response(self, forcing, params, low_response, time):
        t = low_response.shape[-1]
        if t != 641 or time.shape != (641,):
            raise ValueError('unchanged 641-node physical grid required')
        expected = torch.linspace(time[0], time[-1], t, device=time.device, dtype=time.dtype)
        if not bool(torch.allclose(time, expected, rtol=2e-6, atol=2e-6)) or not bool(time[-1] > time[0]):
            raise ValueError('positive-duration uniform full grid required')
        coarse_low = low_response[..., ::self.stride]
        coarse = super().forward(forcing[..., ::self.stride], params, coarse_low, time[::self.stride])
        latent_residual = F.interpolate(coarse-coarse_low, size=t, mode='linear', align_corners=True)
        tau = (time-time[0])/(time[-1]-time[0])
        ramp = -torch.expm1(-32*tau)
        return low_response+ramp*latent_residual

def signed_trajectory_loss(prediction, target, scale, thresholds, boundary_normalizer, config):
    """Signed path error plus full-grid absolute-prefix and increment errors.

    boundary_normalizer is one fixed fit-only scalar, not a minibatch ratio.
    There is no rare-event probability loss, importance clipping, or ODE claim.
    """
    error = (prediction-target)/scale
    distance = torch.abs(target.abs()[..., None]-thresholds).amin(-1)
    weight = 1+config.boundary_boost*torch.exp(-(distance/config.boundary_band).square())
    path = (weight*error.square()).mean()/boundary_normalizer
    pp = torch.cummax(prediction.abs().amax(1), -1).values
    pt = torch.cummax(target.abs().amax(1), -1).values
    prefix = ((pp-pt)/scale.mean()).square().mean()
    increment = torch.diff(error, dim=-1).square().mean()
    return path+config.prefix_weight*prefix+config.increment_weight*increment

@dataclass(frozen=True)
class CurvedFirstPassageSpec:
    duration: float = 8.0
    steps: int = 128
    kappa: float = 0.65

    def __post_init__(self) -> None:
        if (not math.isfinite(self.duration) or self.duration <= 0
                or not isinstance(self.steps, int) or self.steps < 4
                or not math.isfinite(self.kappa) or self.kappa < 0):
            raise ValueError("duration>0, integer steps>=4 and kappa>=0 required")

    def coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        time = np.linspace(0.0, self.duration, self.steps + 1)
        a = np.sin(np.pi * time / (2.0 * self.duration))
        d = self.kappa * np.sin(np.pi * time / self.duration)
        # Endpoint values are mathematical identities, not rounded sines.
        a[0], a[-1], d[0], d[-1] = 0.0, 1.0, 0.0, 0.0
        return a, d


def _latent(z: np.ndarray) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("z must be a finite [N,2] standard-normal latent array")
    return values


def response_paths(z: np.ndarray, spec: CurvedFirstPassageSpec) -> np.ndarray:
    """Vectorized deterministic high-fidelity path oracle, shape [N,steps+1]."""
    latent = _latent(z)
    a, d = spec.coefficients()
    return latent[:, :1] * a[None, :] + (latent[:, 1:2] ** 2 - 1.0) * d[None, :]


def _composite_gauss_legendre(integrand, left: float, right: float,
                              panels: int, order: int = 32) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    width = (right - left) / panels
    total = 0.0
    # Bound the temporary [points,time] matrix for fine time grids.
    for first in range(0, panels, 64):
        count = min(64, panels - first)
        mids = left + (first + np.arange(count) + 0.5) * width
        x = mids[:, None] + 0.5 * width * nodes[None, :]
        values = integrand(x.ravel()).reshape(count, order)
        total += float(0.5 * width * np.sum(values * weights[None, :]))
    return total


def _refined_integral(integrand, left: float, right: float, panels: int,
                      epsabs: float, epsrel: float) -> tuple[float, float, int]:
    previous = _composite_gauss_legendre(integrand, left, right, panels)
    for _ in range(6):
        panels *= 2
        current = _composite_gauss_legendre(integrand, left, right, panels)
        difference = abs(current - previous)
        if difference <= max(epsabs, epsrel * abs(current)):
            return current, difference, panels
        previous = current
    raise ArithmeticError("composite quadrature did not converge at requested tolerance")

SPEC=CurvedFirstPassageSpec(duration=8.,steps=640,kappa=.65)
TIME=np.linspace(0.,8.,641)
INDICES=np.arange(0,641,80)
CONFIG=TemporalConfig(hidden=12,blocks=2,members=1,epochs=24,batch_size=128)


def load_signed_model(path):
    model=new_model()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    return model.eval(),None


def inputs(z,high=False):
    z=np.asarray(z,float)
    if z.ndim!=2 or z.shape[1]!=2 or not np.isfinite(z).all():raise ValueError('finite two-normal coordinates')
    a,d=SPEC.coefficients()
    low=(.9*z[:,:1]*a+.75*(z[:,1:2]**2-1)*d)[:,None,:]
    forcing=(z[:,:1]*a)[:,None,:]
    return dict(params=z,forcing=forcing,low_signed=low,
        **(dict(high_signed=response_paths(z,SPEC)[:,None,:]) if high else {}))


def prefix(paths):
    x=np.asarray(paths)
    if x.ndim!=3 or x.shape[-1]!=641 or not np.isfinite(x).all():raise ValueError('full641 signed paths required')
    return np.maximum.accumulate(np.abs(x).max(1),axis=1)[:,INDICES]


def new_model():return SignedMultirateTemporalOperator(2,1,1,CONFIG,stride=4)


@torch.no_grad()
def normalize(model,data):
    """Same fit-only signed normalization as v17, allowing one response channel."""
    low,high=data['low_signed'],data['high_signed']
    if low.shape!=high.shape or low.shape[1:]!=(1,641) or not np.array_equal(low[...,0],high[...,0]):raise ValueError('aligned signed analytic trajectories')
    for name,key,axes in [('param','params',(0,)),('force','forcing',(0,2)),('low','low_signed',(0,2))]:
        a=np.asarray(data[key],float)
        for suffix,value in [('mean',a.mean(axis=axes,keepdims=True)),('scale',np.maximum(a.std(axis=axes,keepdims=True),1e-4))]:
            getattr(model,name+'_'+suffix).copy_(torch.as_tensor(value,dtype=torch.float32))
    model.residual_scale.copy_(torch.as_tensor(np.maximum(np.sqrt(np.mean((high-low)**2,axis=(0,2),keepdims=True)),.02),dtype=torch.float32))


@torch.inference_mode()
def predict(model,data,full=False):
    model.eval();result=[]
    time=torch.tensor(TIME,dtype=torch.float32)
    for i in range(0,len(data['params']),128):
        x=[torch.as_tensor(np.ascontiguousarray(data[k][i:i+128],dtype=np.float32)) for k in ('forcing','params','low_signed')]
        path=model.signed_response(*x,time).numpy()
        if not np.isfinite(path).all() or np.any(path[...,0]!=0):raise FloatingPointError('invalid true network path')
        result.append(path if full else prefix(path))
    return np.concatenate(result)


def prefix_reference(bound,index):
    """Independent conditional integral over |Z2| for an arbitrary prefix grid.

    Monotone feasible Z1 interval, not terminal-response exceedance. Relative
    quadrature convergence is numerical evidence, not a rigorous error bound.
    """
    if type(index) not in (int,np.int64) or not 0<=index<=640 or bound<=0:raise ValueError('valid prefix event')
    if index==0:return dict(probability=0.,error_estimate=0.,panels=0)
    a,d=SPEC.coefficients();a,d=a[1:index+1],d[1:index+1]
    def integrand(z2):
        c=(z2*z2-1)[:,None]*d
        lower=np.max((-bound-c)/a,axis=1);upper=np.min((bound-c)/a,axis=1)
        fail=np.where(upper<=lower,1.,ndtr(lower)+ndtr(-upper))
        return 2*norm.pdf(z2)*fail
    value,error,panels=_refined_integral(integrand,0.,12.,64,2e-12,2e-7)
    tail=2*norm.sf(12.)
    return dict(probability=float(value+tail/2),error_estimate=float(error+tail/2),panels=panels)
