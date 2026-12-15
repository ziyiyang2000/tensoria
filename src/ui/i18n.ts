export type Lang = "en" | "zh";

export const zh: Record<string, string> = {
  tagline: "浏览器内大语言模型训练实验室",
  train: "▶ 开始训练",
  pause: "❚❚ 暂停",
  step10: "+10 步",
  idle: "空闲",
  training: "训练中",
  paused: "已暂停",
  dataset: "训练语料",
  custom: "自定义",
  architecture: "模型结构",
  lr: "学习率",
  batch: "批大小",
  seed: "随机种子",
  checkpoints: "模型检查点",
  export: "导出权重",
  import: "导入权重",
  lossCurve: "训练遥测",
  trainLoss: "训练损失",
  valLoss: "验证损失",
  attention: "注意力显微镜",
  layer: "层",
  head: "头",
  nextToken: "下一个字符的概率",
  attnHint: "行是查询位置，列是键位置。每一行表示该字符对之前字符（包括自身）的关注程度。将鼠标悬停在格子上查看详情。",
  generate: "文本生成",
  prompt: "提示词",
  temperature: "温度",
  length: "长度",
  generateBtn: "生成",
  tensors: "张量检查器",
  embeddings: "字符嵌入 · 主成分分析",
  embedHint: "每个字符学习到的嵌入向量，投影到前两个主成分上。",
  footer:
    "Tensoria 在浏览器中从零训练一个字符级、GPT 风格的仅解码器 Transformer 大语言模型，使用完全用 TypeScript 原创编写的张量引擎与自动微分。所有计算都在本地完成，不会上传任何数据。",
  step: "步数",
  params: "参数量",
  speed: "毫秒 / 步",
  toksec: "字符 / 秒",
  layers: "层数",
  heads: "注意力头数",
  embd: "嵌入维度",
  context: "上下文长度",
  vocab: "词表大小",
  chars: "字符数",
  off: "关闭",
  entropy: "熵",
  imported: "已导入检查点",
  exported: "已导出检查点",
  pretrainedLoaded: "已加载预训练演示权重，点击“开始训练”可继续训练。",
  rebuild: "从头开始",
  customShort: "文本太短，至少需要 200 个字符。",
  skippedChars: "已跳过 {n} 个不在当前模型词表中的字符。",
  skippedFallback: "提示词里没有当前模型词表中的字符，生成从备用起始符开始。",
  skippedInspectFallback: "这段上下文里没有当前模型词表中的字符，注意力视图改用词表中的第一个字符。",
};

export function applyLang(lang: Lang): void {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n!;
    if (!el.dataset.en) el.dataset.en = el.textContent ?? "";
    el.textContent = lang === "zh" ? (zh[key] ?? el.dataset.en) : el.dataset.en;
  });
}

export function t(lang: Lang, key: string, en: string): string {
  return lang === "zh" ? (zh[key] ?? en) : en;
}
