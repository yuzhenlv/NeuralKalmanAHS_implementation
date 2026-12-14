"""Optional engineering gain continuation; validation always uses original gains."""
from dataclasses import replace
import math


def parse_gains(value):
    gains=tuple(float(v) for v in value.split(','))
    if not gains or any(not math.isfinite(g) or not 0 < g <= 1 for g in gains):
        raise ValueError('curriculum gains must be finite in (0,1]')
    if gains[-1]!=1 or any(a>=b for a,b in zip(gains,gains[1:])):
        raise ValueError('curriculum gains must strictly increase and end at 1')
    return gains


def next_stage(stage,gains,metrics):
    """Advance using training stability only; never change gain within an epoch."""
    if not 0 <= stage < len(gains):raise ValueError('invalid curriculum stage')
    complete=(metrics['triggers']/metrics['sentences'] <= .01
              and metrics['retained_sample_fraction'] >= .99
              and metrics['skipped_sentences']==0)
    return min(stage+1,len(gains)-1) if complete else stage


class TrainingGain:
    def __init__(self,manifest,multiplier):
        self.manifest=manifest
        self.multiplier=multiplier

    def load_scene(self,entry,**kwargs):
        scene=self.manifest.load_scene(entry,**kwargs)
        return replace(scene,gain=scene.gain*self.multiplier)


def update_stage_monitor(progress, stage, advanced_stage, metrics, *, patience=4,
                         max_epochs=8, min_delta=.002):
    """Track within-stage stability progress; return a new resumable state.

    Score averages sentence completion rate and retained sample fraction. Loss
    is not compared between different gains. A promotion resets this monitor.
    """
    if patience < 1 or max_epochs < 1 or not math.isfinite(min_delta) or min_delta <= 0:
        raise ValueError('stage patience, budget and delta must be positive')
    state = dict(progress)
    if advanced_stage != stage:
        state.update(stage_epochs=0, stage_stale=0, stage_best_score=None, stage_stop_reason=None)
        return state
    score = .5*(1-metrics['triggers']/metrics['sentences']+metrics['retained_sample_fraction'])
    best = state.get('stage_best_score')
    improved = best is None or score >= best+min_delta
    state['stage_epochs'] = state.get('stage_epochs', 0)+1
    state['stage_stale'] = 0 if improved else state.get('stage_stale', 0)+1
    state['stage_best_score'] = score if improved else best
    state['stage_stop_reason'] = ('stage_budget_exhausted' if state['stage_epochs'] >= max_epochs else
                                  'stage_stalled' if state['stage_stale'] >= patience else None)
    return state
