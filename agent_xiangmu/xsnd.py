#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多 Agent 协作的智能文档合同审核系统
- Agent 1: 条款提取
- Agent 2: 风险评估
- Agent 3: 合规检查
- Agent 4: 报告生成
支持 OpenAI / 兼容 API，无 API 时自动使用模拟数据演示。
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from abc import ABC, abstractmethod


# ---------- 1. 轻量级 LLM 包装 ----------
class LLMClient:
    """封装大模型调用，自动降级为模拟模式"""
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.use_mock = True
        self.client = None
        if api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key, base_url=base_url)
                self.use_mock = False
                print("✅ 已连接大模型 API")
            except Exception as e:
                print(f"⚠️ 大模型连接失败，启用模拟模式: {e}")
        else:
            print("ℹ️ 未提供 API Key，使用模拟模式演示")

    def chat(self, system_prompt: str, user_message: str, temperature: float = 0.2) -> str:
        if self.use_mock:
            return self._mock_response(system_prompt, user_message)
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # 可替换为其他模型
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature,
                max_tokens=2048
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ API 调用失败，降级为模拟模式: {e}")
            self.use_mock = True
            return self._mock_response(system_prompt, user_message)

    def _mock_response(self, system_prompt: str, user_message: str) -> str:
        """根据系统角色返回合理的模拟结果，用于无 API 时的演示"""
        if "提取" in system_prompt or "条款" in system_prompt:
            return json.dumps({
                "合同标题": "软件开发服务合同",
                "甲乙方": "甲方：某科技公司；乙方：某软件工作室",
                "关键条款": {
                    "付款条款": "项目总费用50万元，签约后付30%，验收后付70%",
                    "交付条款": "乙方应在合同生效后90日内完成开发并交付",
                    "保密条款": "双方应对合作过程中获知的商业秘密保密，期限为合同终止后3年",
                    "违约责任": "逾期交付每日按合同总额0.1%支付违约金，上限10%",
                    "知识产权": "开发成果知识产权归甲方所有，乙方享有署名权"
                }
            }, ensure_ascii=False)
        elif "风险" in system_prompt:
            return json.dumps({
                "风险项": [
                    {"条款": "付款条款", "风险等级": "中", "描述": "验收后支付70%，乙方回款周期长，存在甲方恶意拖延验收的风险"},
                    {"条款": "违约责任", "风险等级": "高", "描述": "违约金上限仅10%，甲方损失可能远超此限，对甲方保护不足"},
                    {"条款": "保密条款", "风险等级": "低", "描述": "保密期限3年偏短，核心技术的保密期建议延长至5年或永久"}
                ],
                "整体风险评级": "中高风险"
            }, ensure_ascii=False)
        elif "合规" in system_prompt:
            return json.dumps({
                "合规检查项": [
                    {"法规": "民法典·合同编", "检查结果": "符合", "说明": "合同要素齐全，意思表示真实"},
                    {"法规": "个人信息保护法", "检查结果": "部分符合", "说明": "未明确涉及个人信息的处理规则，若开发中涉及用户数据需补充"},
                    {"法规": "网络安全法", "检查结果": "待完善", "说明": "未约定数据安全保护义务及应急响应条款"}
                ],
                "合规结论": "存在2项待完善事项，建议补充数据保护条款"
            }, ensure_ascii=False)
        elif "报告" in system_prompt:
            return """
# 合同审核报告

## 1. 基本信息
- 合同名称：软件开发服务合同
- 签约主体：某科技公司（甲方） / 某软件工作室（乙方）

## 2. 核心条款摘要
- 付款：签约付30%，验收后付70%
- 交付：90日内完成
- 保密：3年保密义务
- 违约：逾期每日0.1%，上限10%
- 知识产权：归甲方，乙方署名

## 3. 风险分析
- 【高】违约金上限偏低，甲方风险敞口较大
- 【中】乙方回款周期长，存在验收纠纷隐患
- 【低】保密期限偏短

## 4. 合规检查
- 民法典：符合
- 个人信息保护法：需补充数据处理条款
- 网络安全法：需约定数据安全保障

## 5. 审核结论
合同基础框架完整，但在违约责任上限、数据合规方面存在明显缺陷，建议法务介入修订后再签署。
"""
        return "{}"


# ---------- 2. Agent 基类 ----------
class BaseAgent(ABC):
    """所有 Agent 的抽象基类"""
    def __init__(self, name: str, system_prompt: str, llm: LLMClient):
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm

    @abstractmethod
    def process(self, input_data: Dict) -> Dict:
        """处理输入并返回结构化结果"""
        pass

    def log(self, message: str):
        print(f"🤖 [{self.name}] {message}")


# ---------- 3. 具体 Agent 实现 ----------
class ExtractorAgent(BaseAgent):
    """条款提取 Agent：从合同原文中提取结构化条款"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位资深合同分析专家。请仔细阅读以下合同文本，提取出所有关键条款，并以JSON格式输出。
输出格式：
{
  "合同标题": "合同名称",
  "甲乙方": "签约双方",
  "关键条款": {
    "条款名称": "条款核心内容（简洁概括）"
  }
}
确保提取的条款至少包含：付款、交付、保密、违约责任、知识产权（如存在）。"""
        super().__init__("条款提取Agent", prompt, llm)

    def process(self, input_data: Dict) -> Dict:
        self.log("开始提取合同条款...")
        contract_text = input_data.get("contract_text", "")
        response = self.llm.chat(self.system_prompt, f"合同文本如下：\n\n{contract_text}")
        try:
            extracted = json.loads(response)
        except json.JSONDecodeError:
            # 尝试修复非纯JSON的回复
            extracted = {"原始回复": response}
        self.log("条款提取完成")
        return {"extracted_terms": extracted, "raw_contract": contract_text}


class RiskAssessorAgent(BaseAgent):
    """风险评估 Agent：基于提取的条款识别法律/商业风险"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位合同风险审核专家。根据提取的合同条款JSON，识别其中的潜在风险，评估风险等级（高/中/低），并给出整体风险评级。
输出JSON格式：
{
  "风险项": [
    {"条款": "条款名称", "风险等级": "高/中/低", "描述": "风险说明"}
  ],
  "整体风险评级": "低风险/中风险/高风险/中高风险"
}"""
        super().__init__("风险评估Agent", prompt, llm)

    def process(self, input_data: Dict) -> Dict:
        self.log("开始评估合同风险...")
        terms = json.dumps(input_data.get("extracted_terms", {}), ensure_ascii=False, indent=2)
        response = self.llm.chat(self.system_prompt, f"提取的合同条款：\n{terms}")
        try:
            risks = json.loads(response)
        except json.JSONDecodeError:
            risks = {"原始回复": response}
        self.log("风险评估完成")
        return {**input_data, "risk_assessment": risks}


class ComplianceAgent(BaseAgent):
    """合规检查 Agent：检查合同是否符合相关法规要求"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位法律合规审查专家。请根据合同条款和风险评估结果，检查是否符合中国现行法律法规（如民法典、个人信息保护法、网络安全法等），并给出符合性结论。
输出JSON格式：
{
  "合规检查项": [
    {"法规": "法规名称", "检查结果": "符合/部分符合/不符合/待完善", "说明": "简要说明"}
  ],
  "合规结论": "总体合规性描述"
}"""
        super().__init__("合规检查Agent", prompt, llm)

    def process(self, input_data: Dict) -> Dict:
        self.log("开始合规性检查...")
        combined = json.dumps({
            "条款": input_data.get("extracted_terms"),
            "风险": input_data.get("risk_assessment")
        }, ensure_ascii=False, indent=2)
        response = self.llm.chat(self.system_prompt, f"合同分析结果：\n{combined}")
        try:
            compliance = json.loads(response)
        except json.JSONDecodeError:
            compliance = {"原始回复": response}
        self.log("合规检查完成")
        return {**input_data, "compliance_check": compliance}


class ReportAgent(BaseAgent):
    """报告生成 Agent：汇总所有分析结果，生成自然语言审核报告"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位法律报告撰写专家。请根据下面的结构化数据，撰写一份专业的合同审核报告（Markdown格式）。
报告应包含：
1. 基本信息
2. 核心条款摘要
3. 风险分析（按等级排序）
4. 合规检查
5. 审核结论与建议
报告语言须专业、清晰、直接，便于非法律人员理解。"""
        super().__init__("报告生成Agent", prompt, llm)

    def process(self, input_data: Dict) -> Dict:
        self.log("正在撰写审核报告...")
        combined = json.dumps({
            "提取条款": input_data.get("extracted_terms"),
            "风险评估": input_data.get("risk_assessment"),
            "合规检查": input_data.get("compliance_check")
        }, ensure_ascii=False, indent=2)
        report = self.llm.chat(self.system_prompt, f"合同综合分析数据：\n{combined}", temperature=0.3)
        self.log("报告生成完毕")
        return {**input_data, "final_report": report}


# ---------- 4. 协调器：编排多 Agent 协作流程 ----------
class ContractReviewOrchestrator:
    """按流水线顺序调用各个 Agent，并传递中间结果"""
    def __init__(self, llm: LLMClient):
        self.agents = [
            ExtractorAgent(llm),
            RiskAssessorAgent(llm),
            ComplianceAgent(llm),
            ReportAgent(llm)
        ]

    def review(self, contract_text: str) -> str:
        print("\n" + "="*60)
        print("🚀 启动智能合同审核多 Agent 协作系统")
        print("="*60 + "\n")

        data = {"contract_text": contract_text}
        for agent in self.agents:
            data = agent.process(data)
            print()  # 空行分隔

        print("="*60)
        print("✅ 全部审核任务完成！")
        print("="*60 + "\n")
        return data.get("final_report", "报告生成失败")


# ---------- 5. 示例合同文本（内嵌，便于演示） ----------
SAMPLE_CONTRACT = """
软件开发服务合同

甲方：星辰科技有限公司
乙方：创智软件工作室

根据《中华人民共和国民法典》及相关法律法规，甲乙双方经平等协商，就软件开发服务事宜达成如下协议：

第一条 项目内容
甲方委托乙方开发“智能仓储管理系统”，具体功能需求见附件一。

第二条 费用与支付
项目总费用为人民币伍拾万元整（¥500,000）。支付方式如下：
（1）本合同签订后5个工作日内，甲方向乙方支付合同总额的30%，即¥150,000；
（2）项目验收合格后5个工作日内，甲方向乙方支付剩余70%，即¥350,000。

第三条 交付与验收
乙方应在本合同生效后90个自然日内完成开发并交付测试版本。甲方应在收到交付后15个工作日内组织验收，逾期未提出书面异议视为验收通过。

第四条 保密义务
双方对合作过程中获知的对方商业秘密、技术信息负有保密义务。保密期限自合同终止之日起计算，为期3年。违反保密义务的一方应赔偿对方因此遭受的全部损失。

第五条 违约责任
如乙方逾期交付，每逾期一日，按合同总额的0.1%向甲方支付违约金，但违约金总额不超过合同总额的10%。如甲方逾期付款，每逾期一日，按未付款项的0.05%支付滞纳金。

第六条 知识产权
开发成果的知识产权（包括但不限于著作权、专利申请权）归甲方所有。乙方享有署名权，并可在其宣传材料中列明本项目为成功案例，但不得泄露甲方商业秘密。

第七条 争议解决
因本合同引起的争议，双方应友好协商解决；协商不成的，任何一方均有权向甲方所在地人民法院提起诉讼。

甲方（盖章）：星辰科技有限公司
乙方（盖章）：创智软件工作室
签订日期：2025年6月1日
"""


# ---------- 6. 主程序 ----------
def main():
    # ----- 配置大模型 -----
    # 方式1：使用环境变量 OPENAI_API_KEY 和 OPENAI_BASE_URL（可选）
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    # 方式2：直接在这里填入（仅测试用，生产请用环境变量）
    # api_key = "sk-xxxx"
    # base_url = None  # 或 "https://api.openai.com/v1"

    llm_client = LLMClient(api_key=api_key, base_url=base_url)

    # ----- 开始审核 -----
    orchestrator = ContractReviewOrchestrator(llm_client)
    report = orchestrator.review(SAMPLE_CONTRACT)

    print("📄 最终审核报告：\n")
    print(report)


if __name__ == "__main__":
    main()