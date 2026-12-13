# -*- coding: utf-8 -*-
"""分镜资产 JSON 的形状必须在**入口**判掉，而不是在渲染中途炸。

第 7 轮（2026-12-05）现场依据：``parse_asset`` 以前只问"shots_info 是不是非空列表"，
于是上游写成 ``{"shots_info": ["S01", "S02"]}``（或列表里混一个数字）时它照常返回，
一路走到 ``segment_text`` / ``segment_images`` 的 ``shot.get(...)`` 才抛
``AttributeError: 'str' object has no attribute 'get'`` —— 那是**几分钟准备之后**的崩溃，
报文里没有段号、没有字段名，用户看不出是剧本的问题还是节点的问题。

这里钉三件事：
1. 坏形状进门就 ``ValueError``，且**点名第几项、什么类型**；
2. 好形状照常通过（不误伤），``require_shots=False`` 的空输入仍是空计划；
3. ``shots_info`` 根本不是列表时不许一路"静默 0 镜头"跑完再交付一条空片。

跑法（离线）::

    python tests/test_asset_json_shape.py
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import storyboard as sb   # noqa: E402

GOOD = ('{"global": {"global_prompt": "warm light"}, '
        '"shots_info": [{"id": "S1", "shot": "推开木门", "duration": 3.0, '
        '"appear": {"roles": [1]}}]}')


def _indices(text):
    """把报错文案里点名的序号读出来（「第 2、4 项」→ [2, 4]）。

    断言的是**哪几项被认出来了**，不是措辞——改文案不该改测试，漏了某项必须红。
    """
    m = re.search(u"第 ([0-9、]+) 项", text)
    return [int(x) for x in m.group(1).split(u"、")] if m else []


class AssetShape(unittest.TestCase):
    def test_good_shape_parses(self):
        data = sb.parse_asset(GOOD)
        prompt, seconds = sb.segment_text(data, data["shots_info"][0])
        self.assertIn("推开木门", prompt)
        self.assertEqual(seconds, 3.0)

    def test_list_of_strings_fails_at_the_gate(self):
        """★ 这一条以前会一路跑到渲染中途才 AttributeError。"""
        with self.assertRaises(ValueError) as ctx:
            sb.parse_asset('{"shots_info": ["S01", "S02"]}')
        text = str(ctx.exception)
        self.assertEqual(_indices(text), [1, 2], "要点名是第几项：%s" % text)
        self.assertIn("str", text, "要给出实际类型：%s" % text)
        self.assertIn("duration", text, "要说什么形状才对：%s" % text)

    def test_mixed_list_names_every_bad_index(self):
        with self.assertRaises(ValueError) as ctx:
            sb.parse_asset('{"shots_info": [{"shot":"a","duration":2}, 7, '
                           '{"shot":"c","duration":3}, null]}')
        self.assertEqual(_indices(str(ctx.exception)), [2, 4])

    def test_non_list_shots_info_does_not_become_a_silent_empty_plan(self):
        """``require_shots=False`` 是给"确实没分镜"的路径用的，不是给坏形状开的后门。"""
        for raw in ('{"shots_info": "S01"}', '{"shots_info": {"0": {"shot": "a"}}}',
                    '{"shots_info": 3}'):
            with self.assertRaises(ValueError) as ctx:
                sb.parse_asset(raw, require_shots=False)
            self.assertIn("shots_info", str(ctx.exception))

    def test_empty_input_still_allowed_when_not_required(self):
        self.assertEqual(sb.parse_asset("", require_shots=False),
                         {"duration": 0, "shots_info": []})
        self.assertNotIn("shots_info", sb.parse_asset("{}", require_shots=False))

    def test_fenced_json_still_goes_through_the_shape_check(self):
        """```json 围栏是 LLM 输出的常态，剥壳之后照样要查形状。"""
        with self.assertRaises(ValueError):
            sb.parse_asset('```json\n{"shots_info": ["S01"]}\n```')


if __name__ == "__main__":
    unittest.main(verbosity=2)
