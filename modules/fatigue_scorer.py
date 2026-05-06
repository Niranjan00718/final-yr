"""
fatigue_scorer.py — Centralized 0-100 scale calculation for Fatigue Score.
"""

from config import WT_ECR, WT_BLINK, WT_YAWN, WT_DISTRACTION

class FatigueScorer:
    def __init__(self):
        self.current_score = 0.0

    def compute_score(self, metrics: dict, distraction_duration: float, rule_state: str) -> float:
        """
        Calculates a fatigue score out of 100 based on weighted metrics.
        metrics: from FeatureTracker
        """
        score = 0.0
        
        # 1. ECR Penalty (Lower ECR = Higher fatigue)
        # Normal ECR > 0.25, if ECR < 0.2 then severely fatigued
        ecr = metrics.get('ecr', 0.3)
        if ecr < 0.22:
            score += WT_ECR
        elif ecr < 0.25:
            score += WT_ECR * 0.5
            
        # 2. Blink Penalty (Low blink rate = fatigue)
        blink_rate = metrics.get('blink_rate', 15)
        if blink_rate < 5:
            score += WT_BLINK
        elif blink_rate < 10:
            score += WT_BLINK * 0.5
            
        # 3. Yawn Penalty (High count or continuous yawning)
        is_yawning = metrics.get('is_yawning', False)
        yawn_duration = metrics.get('yawn_duration', 0.0)
        recent_yawns = metrics.get('recent_yawns', 0)
        
        yawn_penalty = min(WT_YAWN, recent_yawns * (WT_YAWN / 4.0)) # max penalty at 4 yawns
        if is_yawning and yawn_duration > 2.0:
            yawn_penalty = WT_YAWN
        score += yawn_penalty
        
        # 4. Distraction Penalty 
        if distraction_duration > 3.0:
            score += WT_DISTRACTION
        elif distraction_duration > 1.5:
            score += WT_DISTRACTION * 0.5
            
        # Hard overrides based on sleep
        if rule_state == "SLEEP":
            score = 100.0
            
        # Smooth and constrain
        score = min(max(score, 0.0), 100.0)
        
        # Apply EMA smoothing to prevent jitter
        alpha = 0.2
        self.current_score = (alpha * score) + ((1 - alpha) * self.current_score)
        
        return self.current_score
