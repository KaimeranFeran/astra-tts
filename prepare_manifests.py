"""Build disjoint Chinese prompt manifests from the sampled source annotations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import unicodedata

from common import ROOT, rows, seed_manifest, utt_seed, write_rows

DATA = ROOT / 'data'
HAN = re.compile(r'[\u3400-\u9fff]')
REGULAR = re.compile(r'[\u3400-\u9fff，。！？、：；…—「」『』《》“”‘’（）,.?!:;\-～· ]+')
QUOTAS = {'dev': {'polyphone': 75, 'long': 75, 'emotion': 50},
          'pilot': {'polyphone': 150, 'long': 150, 'emotion': 100},
          'train': {'polyphone': 3200, 'long': 3200, 'emotion': 1600}}
# Curated lexical contexts denote the reading of one specific character.
READINGS = '''
重 chong2 重新 重复 重来 重逢 重生 重叠 重演 重建 重组 重现 重启 重返 重塑 重获 重温 重合 双重 重整 重置 重写 重读 重做 重见 重修
重 zhong4 重要 重视 重量 严重 沉重 贵重 重大 隆重 尊重 看重 重任 繁重 承重 郑重 慎重 重担 稳重 轻重 重伤 重心 重病 重物 重压 保重
行 xing2 行走 行动 行程 行为 行李 行进 行者 行驶 行踪 行人 前行 旅行 执行 进行 通行 施行 逆行 修行 举行 可行 不行 同行 运行 行刑 行军 行礼 行事 行路 行星 航行
行 hang2 银行 行业 商行 行家 行话 一行字 两行字 同行业 外行 内行 排行 行会 一行诗
长 chang2 长久 长期 长度 长短 很长 漫长 擅长 长途 长远 修长 长枪 长剑 长弓 长夜 长时间 长老 长发 延长 长廊 长生 长河 长袍 长期 长处 细长 生长在
长 zhang3 长大 队长 组长 校长 市长 族长 院长 船长 首长 商会长 增长 成长 生长 长高 年长 长辈 家长 店长 军团长 社长 站长 师长 工长 长女 长子 长官
乐 le4 快乐 欢乐 乐意 乐趣 乐观 乐园 乐于 乐得 苦乐 可乐 乐土 乐子 享乐 乐开花 喜乐 乐事
乐 yue4 音乐 乐器 乐曲 乐队 乐章 奏乐 乐谱 乐师 乐团 管弦乐 乐律
调 diao4 调查 声调 格调 强调 调动 曲调 格调 音调 格调 调度 调转 腔调 语调 单调 调取 调派 调阅 调令
调 tiao2 调整 调节 调理 调和 调教 调味 调料 调试 空调 调配 调剂 调停 调解 协调 调侃 调息
还 hai2 还是 还有 还没 还会 还在 还能 还要 还真 还想 还不 还好 还以为 还说 还得 还算 还请 还不知道
还 huan2 归还 偿还 还书 还钱 折还 还原 返还 还债 还给 奉还 退还 还手
得 de2 得到 得知 获得 取得 得分 失而复得 得意 得罪 得力 得失 得手 得胜 得利 得救 得当 值得
得 dei3 不得不 得赶紧 得小心 得先 得早点 得抓紧 得好好 得设法 得想办法 得等 得走了
都 dou1 都是 都有 都要 都知道 都能 都说 都不 都已经 都会 全都 大都 都好 都在 都得 都被
都 du1 首都 都城 都市 古都 帝都 都督 都护 京都 国都 王都
难 nan2 困难 难道 难过 艰难 难受 难得 为难 难免 难怪 难以 难题 难忘 难听 难看 难办 难说 难懂
难 nan4 灾难 受难 难民 遇难 遭难 磨难 罹难 苦难 落难 劫难 难友
传 chuan2 传说 传来 流传 传播 传送 传递 传统 传闻 传输 传承 相传 传授 传达 传言 传入 传出 传音
传 zhuan4 传记 自传 外传 列传 立传 水浒传
降 jiang4 下降 降低 降落 降临 降雨 降温 降价 升降 降雪 降级 降生 降下来
降 xiang2 投降 降服 招降 归降 诈降 受降 降龙 降妖 降伏 降魔
藏 cang2 隐藏 藏身 收藏 躲藏 藏起来 蕴藏 藏书 藏匿 藏着 藏宝图 私藏 埋藏 行藏 藏品
藏 zang4 宝藏 矿藏 西藏 藏族 道藏 佛藏 大藏经
觉 jue2 觉得 感觉 察觉 发觉 觉悟 知觉 视觉 听觉 自觉 直觉 幻觉 错觉 觉醒 嗅觉 触觉 觉察 不觉
觉 jiao4 睡觉 一觉 午觉 懒觉 补觉 睡个觉
教 jiao1 教书 教他写 教我做 教孩子 教你做 教人写 教我写
教 jiao4 教学 教授 教师 教室 教训 教育 宗教 教会 指教 请教 教团 教堂 教诲 教官 教导 家教 教派 教徒
弹 dan4 子弹 炸弹 炮弹 弹药 弹头 导弹 弹丸 枪弹 实弹 空弹 弹弓
弹 tan2 弹琴 弹奏 弹簧 回弹 反弹 弹跳 弹性 弹出 弹唱 弹指 弹开 弹起来
便 bian4 方便 便利 随便 便宜行事 便捷 便可 便是 便当 便于 顺便 即便 不便 便能 便携 自便 便好 便会
便 pian2 便宜 贪便宜 真便宜
当 dang1 当时 应当 当天 担当 当然 当年 当下 当初 每当 当真 当场 当面 当心 当作 当务之急 相当 当权 当街 当即 当地 当今
当 dang4 上当 当铺 恰当 妥当 适当 不当 当成 当做 典当 当票 当掉
和 he2 和平 温和 柔和 和谐 和气 和好 讲和 祥和 平和 和解 和睦 和缓 和蔼
和 huo2 和面 和泥
和 he4 应和 附和 唱和 一唱一和
数 shu3 数数 数一数 数落 细数 倒数三声 数到 数不清 数一 数一遍 不胜枚举数
数 shu4 数量 数字 数学 次数 无数 多数 少数 分数 数据 数值 计数 数百 数十 数千 数万 人数 天数 总数
过 guo4 过来 过去 通过 经过 过于 过往 不过 如果过 过错 过分 过期 度过 过后 过节 过去了 过道
着 zhao2 着火 着急 着凉 睡着 找着 点着 没着落 着迷 着魔 着慌 着了魔
着 zhuo2 着手 着陆 着装 着重 着力 着眼 执着 沉着 着色 着墨 附着
着 zhe5 看着 听着 等着 带着 站着 坐着 拿着 望着 走着 跟着 抱着 守着 写着 躺着 笑着
处 chu3 相处 处理 处置 处境 处于 处决 处罚 处分 处死 处变不惊 处心积虑 独处
处 chu4 到处 四处 深处 好处 住处 远处 近处 此处 何处 坏处 难处 妙处 高处 痛处 低处 暗处 去处 无处 各处
朝 chao2 朝向 朝着 朝廷 王朝 朝代 朝圣 唐朝 朝政 面朝 朝拜 北朝
朝 zhao1 朝夕 今朝 朝阳 初朝 朝霞 朝露 朝日 一朝 明朝一早 朝气
参 can1 参加 参观 参考 参与 参战 参见 参照 参谋 参赛 参军 参议 参差除外
参 shen1 人参 海参 参汤 参片
量 liang2 测量 打量 量体温 丈量 衡量 量身 量一下 商量 估量
量 liang4 能量 数量 力量 胆量 分量 大量 质量 音量 剂量 容量 重量 电量 量力 少量 流量
相 xiang1 相信 相互 相同 相对 相关 相似 相见 相遇 相伴 相爱 相助 相识 相差 相比 相处 互相 相约 相隔 相连 相聚 相逢 相反 相传 相赠
相 xiang4 真相 相貌 相片 影相 形相 画像照相 将相 宰相 丞相 相机 照相 面相 相册
供 gong1 提供 供应 供给 供电 供水 供养 供需 供不应求 供货 供人 供其 供冷
供 gong4 供奉 供品 口供 招供 供词 供述 佛供 供桌 供神
发 fa1 发现 发生 出发 发出 发光 发展 发明 发给 发觉 发掘 发言 出发点 发火 发疯 发布 发誓 发呆 发动 发作 发芽 发财 发放
发 fa4 头发 理发 长发 短发 白发 黑发 银发 发丝 发梢 发髻 发型 秀发 染发 发卡 发带 发饰
干 gan1 干净 干燥 饼干 干杯 风干 口干 干枯 干粮 干货 干渴 干涸 干瘪 干脆 干扰 干涉 不干涉
干 gan4 干活 干什么 能干 干掉 干劲 干部 干事 干练 实干 干坏事 干得好 干嘛 干一件
露 lu4 暴露 露水 露珠 露营 透露 甘露 朝露 露天 露出 表露 流露 泄露 露宿 雨露 展露 崭露
露 lou4 露面 露馅 露怯 露一手 露马脚
背 bei1 背包 背负 背着书包 背起 背篓 背不动 背回去
背 bei4 背后 背景 后背 墙背 背面 背叛 违背 背影 背刺 背靠 背离 背诵 背对
宿 su4 住宿 宿舍 宿命 露宿 寄宿 宿营 宿敌 借宿 留宿 宿主
宿 xiu3 一宿 两宿 半宿
宿 xiu4 星宿 二十八宿
结 jie1 结果实 结巴 结实 结冰 结晶 结霜 结痂
结 jie2 结束 结果 结局 解决 团结 总结 结论 结婚 结伴 结交 结账 结算 终结 凝结 冻结 缔结 结盟 结案
空 kong1 天空 空间 空气 太空 空中 虚空 星空 高空 真空 空旷 空洞 海空 空荡 空无 空手 空白 空想
空 kong4 有空 没空 空闲 抽空 空位 空缺 空出来 空档 空格 空地 腾空地方 挪空
转 zhuan3 转身 转变 转移 转达 转让 转眼 转折 转向 转交 反转 转头 扭转 转告 转世 转生 转化 转角 转手 转乘
转 zhuan4 转圈 转速 转动 旋转 转了一圈 打转 转个不停 转盘
便 bian4 一便 便不 便也 便可 便将 便要 便得 便想
系 xi4 关系 系统 联系 系列 派系 系主任 学系 体系 连系 系谱 系列化 星系 水系
系 ji4 系上 系好 系紧 系鞋带 系绳 重新系
看 kan1 看守 看管 看门 照看 看护
看 kan4 看见 看着 看来 看到 查看 观看 看法 看过 好看 难看 看待 看清 看得见 看一眼 看望 远看 看书 看病
盛 sheng4 盛开 盛大 胜盛 盛典 盛世 盛宴 兴盛 繁盛 茂盛 旺盛 盛名 强盛 盛情 全盛
盛 cheng2 盛饭 盛满 盛水 盛菜 盛了一碗 盛在
劲 jin4 使劲 费劲 干劲 劲头 用劲 起劲 带劲 没劲 加劲
劲 jing4 强劲 劲风 刚劲 遒劲 劲敌 雄劲
冲 chong1 冲锋 冲突 冲动 冲进 冲上 冲出 冲击 冲洗 冲破 冲向 冲刺 冲过 冲刷
冲 chong4 冲着 冲我 冲你 冲他 冲劲儿
分 fen1 分开 分别 区分 划分 一分钟 分钟 分析 分配 分散 分明 分支 分界 分毫 分心 分离 分手 分寸
分 fen4 身分 身份该词非目标 成分 分量 本分 名分 过分 缘分 份额该词非目标 十分之一除外
奇 qi2 奇怪 奇妙 神奇 奇迹 好奇 珍奇 奇特 惊奇 稀奇 奇异 传奇 新奇 奇观 奇闻 奇遇 好奇心
奇 ji1 奇数 奇偶
没 mei2 没有 没人 没能 没错 没看 没事 没办法 没什么 没关系 没想到 没发现 没空 没听 没去 没说 没用
没 mo4 沉没 淹没 没收 埋没 吞没 湮没 出没 覆没 没顶 没入
强 qiang2 强大 坚强 强者 强烈 强化 强壮 强力 加强 强悍 强盛 强行 强度 自强
强 qiang3 勉强 强迫 强求 强人所难 牵强 强撑 强忍
强 jiang4 倔强
称 cheng1 称为 称呼 称赞 称号 据称 号称 自称 名称 称谓 称职除外 称颂 称霸 对称 简称 俗称 昵称 称重
称 chen4 称职 称心 称意 称心如意
假 jia3 假如 假设 假装 假话 虚假 真假 假货 假象 假说 假名 假扮 假想 伪假 假面 假冒
假 jia4 假日 假期 请假 放假 休假 度假 病假 事假 长假 年假 假条
校 xiao4 学校 校园 校长 同校 校友 校服 母校 校门 校规 高校 分校 院校
校 jiao4 校对 校准 校验 校正 校订 校勘
薄 bao2 薄薄 薄片 薄纸 很薄 太薄 薄饼 薄纱 薄雾偏文学除外
薄 bo2 薄弱 单薄 淡薄 稀薄 刻薄 轻薄 薄情 浅薄 薄礼 薄利 薄雾
柏 bai3 松柏 柏树 柏木
柏 bo2 柏林
曾 ceng2 曾经 不曾 何曾 未曾 曾有 曾在 曾是 曾说 曾见 曾几何时
曾 zeng1 曾祖 曾孙 曾外祖
卷 juan3 卷起 卷走 卷入 卷曲 风卷 卷土重来 席卷 翻卷 卷进
卷 juan4 画卷 书卷 试卷 手卷 画轴卷宗 卷宗 一卷 经卷 卷轴
倒 dao3 倒下 摔倒 打倒 推倒 吹倒 击倒 跌倒 倒塌 绊倒 倒地 跪倒 压倒
倒 dao4 倒是 倒不 倒退 倒车 倒水 倒流 倒转 倒影 倒也 倒像 倒还 倒反 倒过来 倒杯水
散 san3 散漫 散文 松散 零散 懒散 散兵 散装 散落型除外
散 san4 散步 解散 分散 散场 散落 分开散发 散发 驱散 散开 散去 扩散 失散 散播 聚散
闷 men1 闷热 闷着 闷声 不吭声闷住
闷 men4 烦闷 沉闷 苦闷 纳闷 郁闷 闷气 解闷 闷闷不乐
号 hao2 哀号 怒号 号哭 号啕 狂风怒号
号 hao4 号令 信号 编号 号码 号角 称号 代号 记号 问号 符号 口号 号召 封号
恶 e4 恶魔 邪恶 恶毒 恶化 恶劣 恶意 凶恶 险恶 罪恶 恶人 作恶 恶战 恶徒 恶灵
恶 wu4 厌恶 可恶 憎恶 深恶痛绝 好恶 嫌恶
恶 e3 恶心
吓 xia4 吓人 吓死 吓坏 吓了一跳 吓跑 吓到 吓唬 惊吓 吓一跳 受吓
吓 he4 恐吓 威吓 恫吓
应 ying1 应该 应当 应有 尽应 应届 应然
应 ying4 答应 回应 反应 应对 应付 应用 感应 呼应 应变 应声 适应 应急 响应 应验 应聘
'''
# Longer contexts win when several entries cover the same character.
LEXICON = sorted({(word, character, reading) for line in READINGS.splitlines() if line.strip()
                  for character, reading, *words in [line.split()] for word in words
                  if character in word and not any(marker in word for marker in ('除外', '该词'))},
                 key=lambda entry: (-len(entry[0]), entry[0], entry[2]))


def canonical(text):
    return ''.join(HAN.findall(unicodedata.normalize('NFKC', text)))


def check_context(text):
    hits = {}
    for word, character, reading in LEXICON:
        if word not in text:
            continue
        for match in re.finditer(word, text):
            index = match.start() + word.index(character)
            hits.setdefault(index, {'word': word, 'character': character, 'reading': reading, 'index': index})
    return [hits[i] for i in sorted(hits)]


class Dedup:
    def __init__(self):
        self.exact = set()
        self.postings = defaultdict(list)
        self.grams = []

    @staticmethod
    def ngrams(text):
        return {text[i:i+5] for i in range(len(text)-4)}

    def collides(self, text):
        if text in self.exact:
            return True
        grams = self.ngrams(text)
        overlaps = Counter(index for gram in grams for index in self.postings[gram])
        return any(count >= .8 * max(len(grams), self.grams[index]) for index, count in overlaps.items())

    def add(self, text):
        grams = self.ngrams(text)
        self.exact.add(text)
        index = len(self.grams)
        self.grams.append(len(grams))
        for gram in grams:
            self.postings[gram].append(index)


def build_inputs():
    rng = random.Random(42)
    pools = defaultdict(list)
    for dataset in ('starrail', 'genshin'):
        source = DATA / 'source' / dataset
        for path in sorted(source.rglob('*.lab')):
            text = path.read_text(encoding='utf-8-sig', errors='replace').strip()
            text = re.sub(r'\s+', ' ', text)
            if not REGULAR.fullmatch(text):
                continue
            c = canonical(text)
            if not 10 <= len(c) <= 70:
                continue
            reads = check_context(text)
            row = dict(text=text, normalized=c, readings=reads,
                       source=str(path.relative_to(source)), corpus=dataset)
            if len(c) >= 40:
                pools['long'].append(row)
            if reads and len(c) < 40:
                pools['polyphone'].append(row)
            if len(c) < 40 and (re.search(r'[！？?!…～]|(?:啊|呀|吗|呢|吧|啦|哦)[。！？，?!]?', text)):
                pools['emotion'].append(row)
    print('Strata before de-duplication', {key: len(pool) for key, pool in pools.items()}, flush=True)
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def make_manifests(pools, count_only):
    idx = Dedup()
    for name in ['meta.lst', 'hardcase.lst']:
        for row in seed_manifest(ROOT / 'seedtts_data/zh' / name):
            idx.add(canonical(row['text']))
            idx.add(canonical(row['ref_text']))
    references = None if count_only else rows(DATA / 'reference_pool.jsonl')
    if references:
        for row in references:
            idx.add(canonical(row['transcript']))
    partitions = {'dev': [], 'pilot': [], 'train': []}
    pointers = Counter()
    for split, quota in QUOTAS.items():
        for category, size in quota.items():
            accepted = 0
            pool = pools[category]
            while accepted < size and pointers[category] < len(pool):
                row = pool[pointers[category]]
                pointers[category] += 1
                if idx.collides(row['normalized']):
                    continue
                idx.add(row['normalized'])
                partitions[split].append(dict(row, stratum=category))
                accepted += 1
            if accepted != size:
                raise RuntimeError(f'{split}/{category}: only {accepted} of {size} rows after de-duplication')
    for split, items in partitions.items():
        print(split, len(items), dict(Counter(row['stratum'] for row in items)),
              dict(Counter(row['corpus'] for row in items)), flush=True)
    if count_only:
        return
    rng = random.Random(42)
    filenames = {'pilot': 'pilot_400.jsonl', 'train': 'dpo_prompts_8k.jsonl', 'dev': 'dev_fast200.jsonl'}
    for split, items in partitions.items():
        refs = [row for row in references if row['partition'] == ('dev' if split == 'dev' else 'train')]
        rng.shuffle(items)
        output = []
        for seq, item in enumerate(items, 1):
            ref = refs[(seq - 1) % len(refs)]
            utterance = f'{split}_{seq:04d}'
            if not Path(ref['audio']).is_file():
                raise FileNotFoundError(ref['audio'])
            output.append(dict(item, utt_id=utterance, speaker=ref['speaker'], seed=utt_seed(ref['speaker'], utterance),
                ref_audio=ref['audio'], ref_text=ref['transcript'], f0_band=ref['f0_band']))
        write_rows(DATA / filenames[split], output)
    (DATA / 'split_audit.json').write_text(json.dumps({
        'exact_collisions': 0, 'near_duplicate_collisions': 0, 'near_duplicate_rule': '5-gram overlap / max >= 0.80',
        'seedtts_exclusions': ['zh/meta.lst', 'zh/hardcase.lst'], 'counts': QUOTAS,
        'dev_speaker_disjoint': all((a['speaker'] != b['speaker']) for a in references for b in references
                                     if a['partition'] == 'train' and b['partition'] == 'dev'),
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--count-only', action='store_true')
    args = cli.parse_args()
    make_manifests(build_inputs(), args.count_only)
