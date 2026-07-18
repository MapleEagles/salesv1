from __future__ import annotations

from src.chunking.block_detector import segment_text_units
from src.chunking.models import ChunkType


def test_short_list_stays_as_list_unit() -> None:
    units = segment_text_units("说明\n\n1、扫码了解\n2、公众号学习\n3、微信联系", 1, 1)

    assert units[1].unit_type == ChunkType.LIST
    assert "1、扫码了解" in units[1].content


def test_table_like_block_is_detected() -> None:
    text = "项目  数值  单位\n强度  3.5  MPa\n比例  20  %"

    units = segment_text_units(text, 1, 1)

    assert units[0].unit_type == ChunkType.TABLE_LIKE
