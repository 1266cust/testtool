from __future__ import annotations

from typing import List, Tuple

from ..core.models import TestCase

ACTION_RULES: List[Tuple[str, List[str]]] = [
    ("登录认证", ["登录", "登出", "退出", "token", "验证码", "密码", "认证", "鉴权"]),
    # 审批类关键词比通用动作词更具体，需在“新增创建”之前匹配（如“审核申请”应归为审批流转）
    ("审批流转", ["审批", "审核", "驳回", "通过", "流转", "提交审核"]),
    ("新增创建", ["新增", "创建", "新建", "添加", "提交", "申请"]),
    ("编辑修改", ["编辑", "修改", "更新", "变更", "保存"]),
    ("删除禁用", ["删除", "移除", "禁用", "作废", "停用"]),
    ("查询筛选", ["查询", "搜索", "筛选", "过滤", "列表", "详情", "查看"]),
    ("导入导出", ["导入", "导出", "下载", "上传", "模板"]),
    ("支付资金", ["支付", "退款", "扣款", "充值", "提现", "资金"]),
    ("通知消息", ["短信", "邮件", "通知", "消息", "推送", "站内信"]),
    ("权限角色", ["权限", "角色", "菜单", "可见", "越权"]),
]


FUNCTIONAL_CASE_TYPES = {"功能测试", "核心功能测试"}

EXPLICIT_CASE_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "异常测试": ("异常测试", "异常场景", "异常输入", "错误处理", "失败处理", "容错"),
    "边界值测试": ("边界值测试", "边界值", "临界值", "边界场景"),
    "权限测试": ("权限测试", "权限控制", "越权", "角色权限"),
    "稳定性测试": ("稳定性测试", "稳定性", "重复提交", "幂等"),
    "安全测试": ("安全测试", "安全校验", "安全", "越权", "注入", "xss", "敏感数据", "暴力破解"),
    "性能测试": ("性能测试", "性能", "并发", "响应时间", "吞吐"),
    "兼容性测试": ("兼容性测试", "兼容", "浏览器", "终端", "机型"),
    "接口测试": ("接口测试", "接口调用", "api", "http"),
}

ALL_CASE_TYPES_KEYWORDS = ("非功能测试", "所有用例类型", "全部用例类型", "所有类型", "全部类型")


def classify_action(point: str, module_name: str) -> str:
    text = f"{module_name} {point}".lower()
    for action, keys in ACTION_RULES:
        if any(k in text for k in keys):
            return action
    return "通用操作"


def infer_case_type(text: str) -> str:
    haystack = text.lower()
    if any(k in haystack for k in ["性能", "并发", "响应时间", "吞吐"]):
        return "性能测试"
    if any(k in haystack for k in ["安全", "越权", "注入", "鉴权"]):
        return "安全测试"
    if any(k in haystack for k in ["兼容", "浏览器", "终端", "机型"]):
        return "兼容性测试"
    if any(k in haystack for k in ["接口", "api", "http", "返回码"]):
        return "接口测试"
    return "功能测试"


def is_functional_case_type(case_type: str) -> bool:
    """判断是否为默认输出的功能型用例。"""
    return case_type.strip().casefold() in FUNCTIONAL_CASE_TYPES


def is_case_type_requested(case_type: str, requirement_text: str) -> bool:
    """判断需求或用户指令是否明确要求了该用例类型。"""
    normalized_type = case_type.strip().casefold()
    haystack = (requirement_text or "").casefold()
    if any(keyword in haystack for keyword in ALL_CASE_TYPES_KEYWORDS):
        return True
    if normalized_type in FUNCTIONAL_CASE_TYPES:
        return True
    keywords = EXPLICIT_CASE_TYPE_KEYWORDS.get(normalized_type, ())
    return any(keyword in haystack for keyword in keywords)


def filter_cases_to_requested_types(
    cases: List[TestCase],
    requirement_text: str,
) -> List[TestCase]:
    """默认只保留功能型用例；其它类型必须被明确强调才保留。"""
    return [
        case for case in cases
        if is_case_type_requested(case.case_type, requirement_text)
    ]


def infer_priority(text: str, module: str) -> str:
    high_keywords = ["支付", "下单", "资金", "安全", "登录", "注册", "核心", "主流程"]
    medium_keywords = ["查询", "列表", "搜索", "展示"]
    low_keywords = ["导出", "帮助", "关于"]

    haystack = (text + " " + module).lower()

    if any(k.lower() in haystack for k in high_keywords):
        return "P0"
    if any(k.lower() in haystack for k in medium_keywords):
        return "P1"
    if any(k.lower() in haystack for k in low_keywords):
        return "P2"
    return "P1"
