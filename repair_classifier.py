#!/usr/bin/env python3
"""
客服 FAQ 自动分类脚本（修复版）
用途：对用户发来的问题进行自动分类，分配到对应的客服组
修复内容：
  1. API Key 改为从环境变量读取，不再硬编码
  2. 增加异常处理、重试机制和结构化日志
  3. 对 LLM 输出进行校验和归一化
"""

import json
import os
import sys
import logging
import time
from typing import Optional
from dotenv import load_dotenv
import openai

# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# API 配置
# ---------------------------------------------------------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    logger.error("环境变量 OPENAI_API_KEY 未设置，请在运行前在配置文件（.env）中设置该变量。")
    sys.exit(1)

# ---------------------------------------------------------------------------
# 分类常量与校验
# ---------------------------------------------------------------------------
VALID_CATEGORIES = {
    "退款退货", "物流查询", "账号问题", "商品咨询", "投诉建议", "其他"
}

MAX_RETRIES = 3  # API 最大重试次数
BACKOFF_BASE = 2  # 指数退避基数（秒）


def normalize_category(raw: str) -> str:
    """
    校验并归一化 LLM 返回的分类结果。
    如果无法匹配到合法类别，则回退到 "其他" 并记录警告。
    """
    if not raw:
        return "其他"

    # 去除首尾空白及常见中文/英文标点
    cleaned = raw.strip().rstrip("。,，.!！?？")

    # 精确匹配
    if cleaned in VALID_CATEGORIES:
        return cleaned

    # 模糊匹配：包含关系
    for cat in VALID_CATEGORIES:
        if cat in cleaned or cleaned in cat:
            return cat

    logger.warning(f"LLM 返回了未预期的类别: '{raw}'，已回退到 '其他'")
    return "其他"


# ---------------------------------------------------------------------------
# 带重试的 OpenAI 调用
# ---------------------------------------------------------------------------
def call_openai_with_retry(system_prompt: str, user_prompt: str) -> Optional[str]:
    """
    调用 OpenAI API 获取分类结果，带重试机制。
    :param system_prompt: 系统提示语（分类规则和定义）
    :param user_prompt: 用户问题
    :return: 分类结果字符串，或 None 如果失败
    """
    # client = OpenAI(
    #     api_key=OPENAI_API_KEY,
    #     base_url=os.getenv("OPENAI_BASE_URL")
    # )

    last_exception: Optional[Exception] = None

    for attempt in range(MAX_RETRIES):
        try:
            response = openai.chat.completions.create(
                model=os.getenv("VL_MODEL"),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            last_exception = e
            if attempt < MAX_RETRIES - 1:
                wait_time = BACKOFF_BASE ** attempt
                logger.warning(f"API 调用失败 (尝试 {attempt + 1}/{MAX_RETRIES}): {e}")
                logger.info(f"等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
            else:
                logger.error(f"API 调用失败，已达到最大重试次数 ({MAX_RETRIES})")

    raise last_exception


# ---------------------------------------------------------------------------
# 分类逻辑
# ---------------------------------------------------------------------------
def classify_question(question: str) -> str:
    """对单条用户问题进行分类（含输入校验、重试、输出归一化）"""

    # 输入校验：空字符串/None
    if not question or not str(question).strip():
        logger.warning("收到空问题，直接返回 '其他'")
        return "其他"

    system_prompt = """你是一个客服分类助手。请对以下用户问题进行分类。

    ## 分类体系（请严格从以下6个类别中选择一个）：

    1. **退款退货**：用户要求退款、退货、换货，或咨询退款进度
       - 典型场景："我要退货"、"钱什么时候退回来"、"怎么换货"、"申请退款"、"退货地址是什么"
       - 关键特征：用户有明确的业务办理需求或查询具体操作流程

    2. **物流查询**：用户询问包裹位置、配送状态、快递信息
       - 典型场景："快递到哪了"、"什么时候能到"、"包裹显示签收但没收到"、"查看物流"

    3. **账号问题**：用户遇到登录、密码、账号安全等问题
       - 典型场景："密码忘了怎么办"、"账号被锁了"、"怎么修改手机号"、"无法登录"

    4. **商品咨询**：用户询问商品信息、规格、库存、价格等
       - 典型场景："这个商品有蓝色的吗"、"尺码怎么选"、"什么时候补货"、"商品详情"

    5. **投诉建议**：用户对服务、商品质量、业务流程不满，或提出改进建议
       - 典型场景："你们服务太差了"、"我要投诉"、"建议你们加个XX功能"、"商品质量有问题"、"退货流程太麻烦了"、"为什么这么慢"
       - 关键特征：用户表达不满、抱怨、批评，或提出改进意见（即使提到具体业务，重点在吐槽而非办理）

    6. **其他**：不属于以上任何类别的问题
       - 典型场景：闲聊、无法归类的表述、纯辱骂无具体内容

    ## 重要判断规则：
    - **区分"办理业务"和"投诉业务"**：
      - "怎么退货？" → 退款退货（咨询操作流程）
      - "退货流程太麻烦了！" → 投诉建议（抱怨流程设计）
      - "我的退款什么时候到账？" → 退款退货（查询进度）
      - "退款怎么这么慢？" → 投诉建议（抱怨速度）

    - 如果一条问题同时涉及多个类别，以**用户的主要诉求**为准
    - "退款进度查询"归入"退款退货"而非"物流查询"
    - 辱骂类表述如果包含具体投诉内容，归入"投诉建议"；纯辱骂归入"其他"

    请直接回复分类结果，只回复类别名称（不要包含任何其他文字、标点或解释）。"""

    user_prompt = f"用户问题：{question}"

    try:
        # raw_result = call_openai_with_retry(prompt)
        raw_result = call_openai_with_retry(system_prompt, user_prompt)
        if raw_result is None:
            return "其他"
        return normalize_category(raw_result)
    except Exception as e:
        logger.error(f"分类问题 '{str(question)[:50]}...' 时出错: {e}")
        return "其他"


# ---------------------------------------------------------------------------
# 批量处理
# ---------------------------------------------------------------------------
def batch_classify(input_file: str, output_file: str):
    """批量分类，单条失败不中断整体流程"""

    # 读取输入
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            questions = json.load(f)
        logger.info(f"成功读取输入文件，共 {len(questions)} 条记录")
    except FileNotFoundError:
        logger.error(f"输入文件不存在: {input_file}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"输入文件 JSON 格式错误: {e}")
        sys.exit(1)

    results = []
    total = len(questions)

    for idx, item in enumerate(questions, start=1):
        try:
            # 兼容 item 可能缺少字段的情况
            question = item.get('question', '')
            correct_label = item.get('label', '')
            item_id = item.get('id', f'unknown_{idx}')

            category = classify_question(question)
            results.append({
                'id': item_id,
                'question': question,
                'correct_label': correct_label,
                'predicted_category': category
            })
            logger.info(f"[{idx}/{total}] id={item_id}->label:{correct_label} ->result: {category}")

        except Exception as e:
            logger.error(f"处理第 {idx} 条数据时发生未预期错误: {e}")
            results.append({
                'id': item.get('id', f'unknown_{idx}'),
                'question': item.get('question', ''),
                'predicted_category': 'ERROR'
            })

    # 写入输出
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    except IOError as e:
        logger.error(f"写入输出文件失败: {e}")
        sys.exit(1)

    # 统计
    success_count = sum(1 for r in results if r['predicted_category'] != 'ERROR')
    error_count = total - success_count
    logger.info(
        f"分类完成，共处理 {total} 条问题，"
        f"成功 {success_count} 条，失败 {error_count} 条"
    )
    if error_count:
        logger.warning(f"其中 {error_count} 条记录被标记为 'ERROR'，请检查日志")


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python repair_classifier.py <输入文件> <输出文件>")
        sys.exit(1)

    batch_classify(sys.argv[1], sys.argv[2])
