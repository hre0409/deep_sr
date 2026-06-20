"""正式 DSR 练习模块的统一出口，底层复用 dsr_core。"""

# 这些 import 把常用类和函数集中暴露出来。
# 以后外部代码可以直接写 `from dsr import Program, random_search`，
# 不需要记住它们分别在哪个子文件里。
from .cache import CacheEntry, ProgramCache
from .library import TokenLibrary
from .policy import LSTMPolicy
from .program import Program
from .random_sampler import RandomSamplerConfig, RandomProgramSampler
from .random_search import SearchResult, random_search
from .reward import RewardResult, compute_reward
from .sampler import START_TOKEN, SampleResult
from .training_step import RiskSeekingUpdateResult, risk_seeking_update

# __all__ 用来声明这个包希望公开给外部使用的名字。
# 当别人写 `from dsr import *` 时，只会导入下面这些接口。
__all__ = [
    "CacheEntry",
    "LSTMPolicy",
    "Program",
    "ProgramCache",
    "RandomProgramSampler",
    "RandomSamplerConfig",
    "RiskSeekingUpdateResult",
    "RewardResult",
    "START_TOKEN",
    "SampleResult",
    "SearchResult",
    "TokenLibrary",
    "compute_reward",
    "random_search",
    "risk_seeking_update",
]
