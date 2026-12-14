"""Fixed-population checkpoint comparison; thresholds are engineering settings."""
import math


def audio_qualified(row, min_output_db=-12.):
    error = row.get('normalized_audio_rmse')
    level = row.get('output_level_db')
    return bool(not row['failed'] and error is not None and level is not None
                and math.isfinite(error) and math.isfinite(level)
                and 0 <= error < 1 and level >= min_output_db)


def quality_summary(rows, min_output_db=-12.):
    if not rows or not math.isfinite(min_output_db):
        raise ValueError('nonempty evaluation and finite threshold required')
    qualified = [audio_qualified(row, min_output_db) for row in rows]
    # Unstable, unscorable, muted or worse-than-silence cases retain unit cost.
    # Denominator always includes every scene, never only the survivors.
    cost = sum(row['normalized_audio_rmse'] if ok else 1.
               for row, ok in zip(rows, qualified))/len(rows)
    return dict(audio_qualified_sentences=sum(qualified), audio_qualified_rate=sum(qualified)/len(rows),
                audio_total_sentences=len(rows), bounded_audio_cost=cost)


def selection_key(metrics):
    """More usable scenes, then more stable scenes, then lower all-scene cost."""
    if not metrics['audio_qualified_sentences']:
        return None
    return [-metrics['audio_qualified_rate'], metrics['failure_rate'], metrics['bounded_audio_cost']]
