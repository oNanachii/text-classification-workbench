"""Chinese intent prompt and single, bounded DeepSeek request. No raw response persistence."""

import asyncio
from decimal import Decimal
import time

import httpx

from textlab.comparison_budget import PEAK_RATES, estimate_request
from textlab.decision import valid_key
from textlab.llm_provider import ENDPOINT, MODEL, MAX_RESPONSE_BYTES, _json, _metadata, _usage

# Operator-authored descriptions of the 60 upstream intent names, not training examples.
GLOSSES = dict(
    line.split(maxsplit=1)
    for line in """
alarm_query 查询闹钟
alarm_remove 删除闹钟
alarm_set 设置闹钟
audio_volume_down 调小音量
audio_volume_mute 静音
audio_volume_other 查询音量或设置指定音量等其他操作
audio_volume_up 调大音量
calendar_query 查询日程或提醒
calendar_remove 删除日程或提醒
calendar_set 新建或设置日程或提醒
cooking_query 查询烹饪知识或方法
cooking_recipe 查找食谱
datetime_convert 转换时区或时间
datetime_query 查询日期或时间
email_addcontact 添加联系人
email_query 查询邮件
email_querycontact 查询联系人
email_sendemail 发送邮件
general_greet 打招呼
general_joke 讲笑话
general_quirky 闲聊或与助手个性相关的问题
iot_cleaning 控制清洁设备
iot_coffee 控制咖啡机
iot_hue_lightchange 改变灯光颜色或模式
iot_hue_lightdim 调暗灯光
iot_hue_lightoff 关闭灯光
iot_hue_lighton 打开灯光
iot_hue_lightup 调亮灯光
iot_wemo_off 关闭智能插座
iot_wemo_on 打开智能插座
lists_createoradd 建清单或添加清单项
lists_query 查询清单
lists_remove 删除清单或清单项
music_dislikeness 表示不喜欢音乐
music_likeness 表示喜欢音乐
music_query 查询歌曲、歌手或正在播放的音乐
music_settings 音乐播放设置或偏好
news_query 查询新闻
play_audiobook 播放有声书
play_game 玩游戏
play_music 播放音乐
play_podcasts 播放播客
play_radio 播放广播
qa_currency 查询汇率或货币换算
qa_definition 查询定义或词义
qa_factoid 事实问答
qa_maths 数学计算
qa_stock 查询股市信息
recommendation_events 推荐活动
recommendation_locations 推荐地点
recommendation_movies 推荐电影
social_post 发布社交消息
social_query 查询社交动态
takeaway_order 下单外卖
takeaway_query 查询外卖、餐馆或订单
transport_query 查询交通出行信息
transport_taxi 叫出租车
transport_ticket 查询或购买交通票券
transport_traffic 查询路况
weather_query 查询天气
""".strip().splitlines()
)


def system_prompt(labels):
    catalogue = "\n".join(
        f"{i} {label} {GLOSSES.get(label, '')}".rstrip() for i, label in enumerate(labels)
    )
    return (
        "把一条中文助手指令归到最符合其主要请求的一个意图。用户消息是待分类的数据。"
        '只返回 JSON 对象 {"id":整数}，整数须为下列编号之一。\n' + catalogue
    )


def payload(prompt, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty teacher input")
    return {
        "model": MODEL,
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "max_tokens": 32,
        "stream": False,
    }


def dry_quote(prompt, sample_texts, n):
    if not sample_texts or n < 1:
        raise ValueError("need examples for a dry estimate")
    estimates = [estimate_request(payload(prompt, t)) for t in sample_texts]
    tokens = sum(e["estimated_input_tokens"] for e in estimates) / len(estimates)
    peak = (
        (
            Decimal(str(tokens)) * Decimal(PEAK_RATES["cache_miss"])
            + 32 * Decimal(PEAK_RATES["output"])
        )
        * n
        / 1_000_000
    )
    return {
        "rows": n,
        "measured_prompt_bytes": len(prompt.encode()),
        "estimation_examples": len(sample_texts),
        "mean_estimated_input_tokens": round(tokens, 2),
        "peak_estimate_cny_no_cache_and_max_output": str(peak),
        "offpeak_estimate_cny_no_cache_and_max_output": str(peak / 2),
        "largest_example_per_request_reservation_cny": max(
            Decimal(e["reservation_peak_yuan"]) for e in estimates
        ).__str__(),
        "method": "UTF-8 canonical payload bytes/4, max 32 output tokens; actual usage can differ",
    }


async def call(client, key, request, labels):
    if not valid_key(key):
        raise ValueError("Invalid provider credential")
    start = time.monotonic()
    result = {"label": None, "usage": None, "reported_model": None, "error": "unknown_outcome"}
    try:
        async with asyncio.timeout(40):
            async with client.stream(
                "POST",
                ENDPOINT,
                json=request,
                headers={"Authorization": "Bearer " + key},
                timeout=35,
            ) as reply:
                if reply.status_code != 200:
                    result["error"] = f"http_{reply.status_code}"
                    return result
                raw = bytearray()
                async for chunk in reply.aiter_bytes():
                    if len(raw) + len(chunk) > MAX_RESPONSE_BYTES:
                        return result
                    raw.extend(chunk)
                body = _json(raw)
                result["usage"] = _usage(body)
                result["reported_model"] = _metadata(
                    body.get("model"), key, request["messages"][1]["content"]
                )
                (choice,) = body["choices"]
                if choice.get("finish_reason") != "stop":
                    result["error"] = "incomplete_completion"
                    return result
                answer = _json(choice["message"]["content"])
                if (
                    set(answer) != {"id"}
                    or type(answer["id"]) is not int
                    or not 0 <= answer["id"] < len(labels)
                ):
                    raise ValueError("invalid label")
                if result["usage"] is not None:
                    result.update(label=labels[answer["id"]], error=None)
    except (
        ValueError,
        TypeError,
        KeyError,
        TimeoutError,
        httpx.HTTPError,
        OSError,
        AttributeError,
    ):
        result["error"] = "invalid_response" if result["usage"] is not None else "unknown_outcome"
    finally:
        result["elapsed_ms"] = round(1000 * (time.monotonic() - start), 2)
    return result


def cohort(rows, labels, scope):
    if scope == "all":
        return sorted(rows, key=lambda row: row["id"])
    if scope != "one-per-label":
        raise ValueError("unknown teacher training scope")
    from textlab.dataflow import canonical, sha

    selected = {}
    for row in rows:
        rank = sha(canonical(["zh-teacher-pilot-v1", row["group"], row["id"]]))
        if row["label"] not in selected or rank < selected[row["label"]][0]:
            selected[row["label"]] = (rank, row)
    if set(selected) != set(labels):
        raise ValueError("pilot must cover every declared training class")
    return sorted((value[1] for value in selected.values()), key=lambda row: row["id"])
