"""cupbar: 퍼시스턴트 cup product (H1 x H1 -> H2, 모든 차수와 k겹 곱, cup-length), Steenrod square, 삼중 Massey 곱 (F2).
hettda.cup, hettda.steenrod, hettda.cuplength, hettda.massey 가 씁니다. 코경계 축약은 het/coch.cpp (없으면 파이썬).

method='fast' (기본, H2 바코드가 있을 때): cup 상은 H2의 부분 모듈이라 그 막대마다 왼쪽 끝이 같고 더 오래 사는 H2 막대가
있습니다(유도 매칭). 그래서 H2 바코드만 보고 곱할 쌍과 탄생 후보를 먼저 정합니다. method='reference': 시간이 겹치는 모든 쌍.
둘의 결과는 같습니다 (tests/test_hettda.py).
"""
from .cohomology import Bar, persistent_cohomology, persistent_cohomology_reference
from .cup import CupEngine, CupResult, cup_persistence
from .fast import FastCup, candidates, h2_barcode
from .filtration import Flag2, vr_edges
from .flagk import FlagK, TooLarge, persistent_cohomology_k
from .steenrod import SteenrodResult, sq_terms, steenrod_persistence
from .products import CupLengthResult, cup_length_persistence
from .massey import MasseyResult, massey_persistence

__all__ = ["cup_persistence", "CupResult", "CupEngine", "FastCup", "candidates", "h2_barcode", "Flag2", "vr_edges",
           "persistent_cohomology", "persistent_cohomology_reference", "Bar", "FlagK", "TooLarge",
           "persistent_cohomology_k", "steenrod_persistence", "SteenrodResult", "sq_terms", "cup_length_persistence",
           "CupLengthResult", "massey_persistence", "MasseyResult"]
