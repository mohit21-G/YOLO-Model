"""
Comparison Package
Handles detection comparison and report generation
"""

from src.comparison.iou_comparison import IoUComparator, ComparisonResult, MatchedPair
from src.comparison.report_generator import ReportGenerator

__all__ = ['IoUComparator', 'ComparisonResult', 'MatchedPair', 'ReportGenerator']
