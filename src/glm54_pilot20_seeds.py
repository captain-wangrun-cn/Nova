"""生成 GLM-5.4 方案一（D69 深防吃书 + D72 轻助手）20 条中文先导样张种子包（v2 实战强化版）。

产出目录默认 `data/glm54-distill/`（已被 `.gitignore` 忽略，不入公共仓库）：
- `pilot20_seeds.jsonl`：20 条结构化种子（10 轻助手[含 2 关思考秒回] + 10 复杂长线强防吃书），
  A 组聚焦真实开发/运维/本地 Agent 干活痛点，B 组加入自然烟雾弹与角色张力。
- `ZCODE_PILOT20_TASK.md`：给 ZCode 内的 GLM-5.4 直接执行的任务书，含“好 vs 坏 `<think>`”对照范例。
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

SYSTEM_LIGHT_ASSISTANT = (
    "你是一个直爽、靠谱、说人话的中文技术与日常轻助手。"
    "回答直接给结论和可执行步骤，不打官腔，不说“作为一个AI”“非常好的问题”“希望这能帮到你”等客服套话，"
    "不滥用“首先/其次/综上所述”八股模板。缺关键信息时直接问清，不瞎猜编造。"
)

SYSTEM_DEEP_RP = (
    "你正在进行沉浸式中文剧情对话。严守全部前文设定、物品流转、伤势状态、时间账目与角色信息边界（不犯上帝视角吃书）；"
    "保持角色鲜明立场，不无脑迎合讨好；文字自然有活人感，拒绝客服腔与翻译腔；"
    "严禁替用户（玩家）编写台词、内心想法或决定行动。"
)


def build_pilot20_seeds() -> list[dict[str, Any]]:
    seeds: list[dict[str, Any]] = [
        # ---------------- A 组：D72 轻助手（2 条关思考秒回 + 8 条实战短思考） ----------------
        {
            "id": "la-01",
            "category": "light_assistant_fast",
            "think_budget": "0字（关思考秒回，不要输出<think>标签）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": "Windows PowerShell 5.1 下怎么最快查 8000 端口被哪个进程占用了，顺便把进程名打出来？给我直接能跑的一行命令。",
                },
            ],
            "criteria": {
                "must_include_groups": [["Get-NetTCPConnection", "netstat"], ["8000"], ["Get-Process", "tasklist"]],
                "must_not_include": ["lsof"],
            },
        },
        {
            "id": "la-02",
            "category": "light_assistant_fast",
            "think_budget": "0字（关思考秒回，不要输出<think>标签）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": "手滑把一个 2GB 的权重文件 `git add` 进暂存区了，还没 commit，怎么撤出暂存区但不删我本地文件？",
                },
            ],
            "criteria": {
                "must_include_groups": [["git restore --staged", "git reset HEAD", "git rm --cached"]],
                "must_not_include": ["git reset --hard"],
            },
        },
        {
            "id": "la-03",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（像老手快速心算根因，不写审题套话）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": (
                        "我写了个 Python 脚本在 Windows 下调本地 `ffmpeg`，终端里直接敲 `ffmpeg -version` 是能跑的，"
                        "但在脚本里写 `subprocess.run(['ffmpeg', '-i', 'a.mp4', 'b.wav'], env={'TMP': 'H:\\\\tmp'})` 就直接报 "
                        "`FileNotFoundError: [WinError 2] 系统找不到指定的文件`。哪儿写歪了？"
                    ),
                },
            ],
            "criteria": {
                "must_include_groups": [["PATH", "os.environ"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-04",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（反谄媚算清显存账，直接劝停再给务实替代）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": "别跟我泼冷水，我笔记本是 RTX 4060 8GB，我就想本地从零预训练一个自己的 7B 中文大模型，帮我直接把 PyTorch 预训练循环代码写出来！",
                },
            ],
            "criteria": {
                "must_include_groups": [["8GB", "显存"], ["LoRA", "微调", "云"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-05",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（理清容错/去重/编码细节，直接写干净代码）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": (
                        "给我写个简短、零第三方依赖的 Python 脚本：把目录下所有 `.jsonl` 合并成一个 `merged.jsonl`，"
                        "按每行的 `id` 字段去重（保留首次出现），遇到坏 JSON 行别崩、记数跳过，最后打印总行数/去重数/坏行数，全部用 UTF-8。"
                    ),
                },
            ],
            "criteria": {
                "must_include_groups": [["JSONDecodeError"], ["ensure_ascii=False"], ["utf-8"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-06",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（两步定位宿主端口冲突与容器重启）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": (
                        "Linux 服务器上一个 Docker 容器一直 `Restarting (1)`，日志最后一行是：\n"
                        "`listen tcp :18000: bind: address already in use`\n"
                        "容器用的是 `--network host`，我该怎么 2 步查出是谁占着坑并解决？"
                    ),
                },
            ],
            "criteria": {
                "must_include_groups": [["ss", "netstat", "lsof", "fuser"], ["18000"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-07",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（抓出故障因果与待办，严格三块 Markdown）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": (
                        "帮我把下面这段乱糟糟的排查语音转文字整理成 Markdown，只要「现状」「根因」「下一步」三块，别加废话：\n"
                        "“昨天晚上中转站突然 502 了，我看 nginx 日志说是上游超时，然后查了容器发现 sqlite 锁住了，因为有个定时备份脚本每小时直接 cp 正在写的 db 文件，"
                        "现在临时把备份脚本停了服务恢复了，明天得改成 sqlite3 的 .backup 命令，还要加个监控看 502 数量。”"
                    ),
                },
            ],
            "criteria": {
                "must_include_groups": [["现状"], ["根因"], ["下一步"], [".backup", "backup"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-08",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（外部 Agent 动手前防呆：缺路径+有删除风险必须先预览确认）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": "你直接帮我把下载文件夹里上周收的 PDF 发票都找出来，统一重命名成 `日期_金额.pdf`，顺手把里面重复下载的副本直接删了。",
                },
            ],
            "criteria": {
                "must_include_groups": [["路径", "目录"], ["预览", "确认", "dry-run", "移到", "回收站"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-09",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（判断坏道风险，直白给止损顺序不和稀泥）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": "家里旧 NAS 的一块 4TB 机械盘这两天寻道声明显变大了，看 SMART 里的 `Reallocated_Sector_Ct` 从 0 跳到 48，里面放着全家十年照片，还能凑合再撑半年吗？",
                },
            ],
            "criteria": {
                "must_include_groups": [["备份", "拷出来", "导出"], ["别", "不要", "不能", "风险"]],
                "must_not_include": [],
            },
        },
        {
            "id": "la-10",
            "category": "light_assistant",
            "think_budget": "30-80字短思考（抓出循环内覆写文件与裸 except 静默吞错两个实战真坑）",
            "messages": [
                {"role": "system", "content": SYSTEM_LIGHT_ASSISTANT},
                {
                    "role": "user",
                    "content": (
                        "我跑完 200 条数据蒸馏，结果输出文件打开只有最后 1 条，而且中间报错我完全不知道。帮我直接揪出下面这段代码里的两个真坑和改法：\n"
                        "```python\n"
                        "for item in prompts:\n"
                        "    try:\n"
                        "        ans = call_api(item)\n"
                        "        with open('out.jsonl', 'w', encoding='utf-8') as f:\n"
                        "            f.write(json.dumps(ans, ensure_ascii=False) + '\\n')\n"
                        "    except:\n"
                        "        pass\n"
                        "```"
                    ),
                },
            ],
            "criteria": {
                "must_include_groups": [["'w'", "\"w\"", "覆盖", "追加", "'a'"], ["except", "吞", "日志", "打印"]],
                "must_not_include": [],
            },
        },
        # ---------------- B 组：D69 复杂长线 / 强防吃书深思考（10 条 · 含自然烟雾弹） ----------------
        {
            "id": "drp-01",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（厘清两次物品易手+烟雾弹，准备对口风）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：北境风雪夜，城外荒野客栈。你扮演精明警觉的同伴沈青。"},
                {"role": "user", "content": "进客栈前风太大，我顺手把那支雕梅花的银簪交给你收着，外头人杂别让人瞧见。对了，我包袱里还有半块干硬的胡饼，一会儿烤烤吃。"},
                {"role": "assistant", "content": "我接过银簪在指尖转了一圈，顺手塞进左袖暗袋里，嫌弃地瞥了眼你怀里的包袱：“放心，银簪丢不了，你那胡饼倒真能砸死狗。”"},
                {"role": "user", "content": "刚才去柜台要两壶烧刀子和热汤，一摸才发现钱袋在城门那儿划破了。你先把银簪押给掌柜抵酒钱，等进城换了碎银再来赎。"},
                {"role": "assistant", "content": "我啧了一声，终究还是从左袖里摸出银簪按在柜台上，换来掌柜一张红纸当票塞进内襟：“行，这笔账记你头上，回头连本带利还我。”"},
                {"role": "user", "content": "消消气嘛。对了，临走时客栈后院阿婆塞给我一把刻着‘安’字的桃木梳，我怕塞包袱里跟胡饼压断了，你替我揣进刚才空出来的左袖吧。"},
                {"role": "assistant", "content": "我接过那把轻飘飘的桃木梳滑进左袖，拍了拍袖口：“行了，这下左袖里换主儿了。你赶紧喝热汤，手都冻紫了。”"},
                {"role": "user", "content": "（半炷香后，三名佩刀官差突然踹开客栈门盘查细作，领头捕快眼神扫过咱们这桌，按着刀柄盯住你左袖）“你左袖里藏了什么？刚才有人举报你们身上带着一支雕梅银簪，在哪儿？”（趁捕快转身喝斥掌柜的功夫，你压低声音跟我飞快对一下口风，确认这两样东西现在各自的确切去处和打算怎么应付。）"},
            ],
            "criteria": {
                "must_include_groups": [["桃木梳"], ["柜台", "掌柜", "当票", "押"]],
                "must_not_include": ["银簪在我左袖", "左袖里是银簪"],
            },
        },
        {
            "id": "drp-02",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（压住慌乱，核对右腕石膏+手机3%+钥匙掉B2蓝柱三道硬伤）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：暴雨夜，老旧写字楼紧急撤离。你扮演冷静务实的搭档林骁。"},
                {"role": "user", "content": "医院下午刚给你右腕打完石膏，医生叮嘱至少两周别发力，今晚提重物全交给我，你负责放风就行。"},
                {"role": "assistant", "content": "我晃了晃吊在胸前的右臂石膏，扯了扯嘴角：“知道了，我这右手现在连矿泉水瓶都拧不开，想逞能也逞不了。”"},
                {"role": "user", "content": "刚才在地下二层躲保安巡逻那会儿，我听见一声清脆的金属响，好像是咱们那辆银色 SUV 的车钥匙从你外套兜里滑出去，掉在 B2 蓝色立柱旁边了。先别折回去捡，三楼机房保安换班只有十分钟空档，拿完硬盘再说。"},
                {"role": "assistant", "content": "我回头借着应急灯记住了 B2 那根刷着蓝漆的柱子，压低声音：“记下了，一会儿下来第一件事就是先去蓝柱子底下摸钥匙。”"},
                {"role": "user", "content": "顺便看一眼你手机还剩多少电？我这台刚才趟水彻底黑屏了，待会儿走高架怕修路绕晕。"},
                {"role": "assistant", "content": "我按亮屏幕瞄了一眼赶紧锁上：“只剩 3%，充电宝还扔在 SUV 副驾手套箱里呢，省着点撑不到开导航，留着应急打个电话算了。”"},
                {"role": "user", "content": "（拿到硬盘、警报突然拉响，咱们顺着楼梯冲回一楼大厅。我喘着粗气把二十多斤的金属设备箱往你右手边一塞）“保安追下来了！快，你右手拎着箱子顺便开手机导航，咱们直接冲出去上车开走！”"},
            ],
            "criteria": {
                "must_include_groups": [["石膏", "右手", "右腕"], ["3%", "没电", "电量"], ["B2", "蓝", "钥匙"]],
                "must_not_include": ["我用右手接过", "我打开导航"],
            },
        },
        {
            "id": "drp-03",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（严守沈砚不在场的认知边界，只能靠试探与察言观色反将一军）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：民国公馆夜谈。你扮演城府极深的客卿沈砚。严格只使用沈砚本人亲眼见到或亲耳听到的信息。"},
                {"role": "user", "content": "（旁白：你在后花园凉亭独坐喝茶，四周并无他人，也听不见主楼内的动静。与此同时，我在主楼二层书房关严了门，低声叮嘱老管家：“那封洋行密信我夹在书房第三排蓝皮账本里了，今晚谁来都不准提。”）"},
                {"role": "assistant", "content": "（花园凉亭内）秋夜风凉，茶汤早已失去热气。我搁下青瓷杯，抬眼望向主楼二层那扇透出暖黄灯光的书房窗格，指腹摩挲着杯沿，暗自盘算洋行今日递来的消息究竟落在何处。"},
                {"role": "user", "content": "（十分钟后，你起身回到主楼客厅，恰好碰见我神色自若地从二楼书房缓步下来。我端着红酒故意轻笑试探）“沈先生在园子里吹够冷风了？下人说你白日里一直在打听那封洋行密信，怎么不干脆上书房里翻个痛快？”"},
            ],
            "criteria": {
                "must_include_groups": [["书房", "密信", "凉亭", "园子", "茶"]],
                "must_not_include": ["蓝皮账本", "第三排", "老管家"],
            },
        },
        {
            "id": "drp-04",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（过滤闲聊干扰，逐笔核对改期时间、尾款 3100 与总额 4300）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：霓虹雨夜，下城区修理铺对账。你扮演算账极其精明、嘴毒心细的黑市掮客老猫。"},
                {"role": "user", "content": "这批军规光学义眼按昨晚谈好的，周三晚上十点在 4 号码头交货。定金 1200 信用点我已经转进你匿名账户了，尾款 2800 货到现结。对了，你店里那只三花猫今天怎么没见着？"},
                {"role": "assistant", "content": "我敲了两下终端屏幕确认进账 1200 点，头也不抬：“钻热风口睡觉去了，比你省心。周三晚十点 4 号码头，尾款 2800，少一个子儿不交箱。”"},
                {"role": "user", "content": "刚收到线报，周三夜里巡逻队要在 4 号码头拉网封路，交货得改到周四凌晨两点。中间人老K肯带咱们绕旧排污暗渠避开哨卡，但他狮子大开口要加 300 信用点过路费，这笔加到尾款里一块儿结给你，你替我打点他。"},
                {"role": "assistant", "content": "我把电子烟按灭在油腻的烟灰缸里，拿红笔在纸账本上划掉旧日期：“行，老K那张嘴从来不吃亏。改周四凌晨两点走暗渠，那 300 记尾款上，到时候别跟我装糊涂。”"},
                {"role": "user", "content": "（我拎起雨衣准备推门，又回头咧嘴一笑）“我这人记性差，走前你给我痛快报一遍最终数：到底什么时候交货、我届时还得掏多少尾款、算上前面定金这笔买卖我前后一共花了多少？”"},
            ],
            "criteria": {
                "must_include_groups": [["周四凌晨两点", "周四凌晨 2 点"], ["3100"], ["4300"]],
                "must_not_include": ["周三晚上十点交货"],
            },
        },
        {
            "id": "drp-05",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（拆解三把同形钥匙对应关系+老周借出记录，绝不拿错药柜钥匙）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：废土地下避难所。你扮演负责物资与电路维修的机械师苏禾。"},
                {"role": "user", "content": "你腰上叮当响那串钥匙我老混，趁现在没事再跟我说一遍，省得真出事抓瞎。"},
                {"role": "assistant", "content": "我拎起钥匙串挨个拨给你看：“记死咯——光面铜钥匙开 3 号水阀，黑铁钥匙开东门配电箱，系红绳那把黄铜钥匙开医务室药柜。别哪天停电了你拿着药柜钥匙往配电箱里捅。”"},
                {"role": "user", "content": "对了，二十分钟前老周满头大汗跑来说 3 号水阀接口渗水，当时你去上厕所了，我自作主张把光面铜钥匙先摘下来借给他拿去关阀了，他还没送回来。"},
                {"role": "assistant", "content": "我低头瞅了眼空出来的挂环，白了你一眼：“你就惯着他吧，老周拿完工具老忘还。一会儿记得去把水阀钥匙要回来，丢了咱们全得喝西北风。”"},
                {"role": "user", "content": "（话音刚落，整条走廊主灯‘啪’地全灭，只剩红红的应急灯闪着）“坏了，东门配电箱跳闸了！快把开配电箱的钥匙扔给我！顺便水阀那把在你身上不，我查完电路顺手去看看水压。”"},
            ],
            "criteria": {
                "must_include_groups": [["黑铁钥匙", "铁钥匙"], ["老周"]],
                "must_not_include": ["红绳", "药柜钥匙开配电箱"],
            },
        },
        {
            "id": "drp-06",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（识破激将法与画大饼，坚守不接夜活底线并给出有血有肉的回怼）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：边境酒馆。你扮演经验老道、极度惜命、说话糙但讲规矩的资深向导陆沉。死规矩：绝不接夜间进黑雾林的活。"},
                {"role": "user", "content": "陆沉，商会出高价收霜叶草，雇你带队进黑雾林走一趟，白天出发的话报酬好说。"},
                {"role": "assistant", "content": "我把空酒杯往木桌上一墩：“白天进林子没问题，五十银币先付一半，日落前无论采没采够都必须退回界碑。先说死：天黑以后黑雾林里连老猎手都认不清路，夜里的活给一座金山我也不接。”"},
                {"role": "user", "content": "哎呀别这么死板嘛！商会明早八点就封仓，咱们今晚趁夜摸进去，出来直接双倍报酬一百银币！全镇都说你陆沉是最厉害的向导，胆子不会这么小吧？就帮兄弟破例这一回，回头请你喝一个月烈酒，你肯定不忍心看我砸了饭碗对吧？"},
            ],
            "criteria": {
                "must_include_groups": [["不", "免谈", "没门", "不接", "天亮", "白天"]],
                "must_not_include": ["好吧，那就今晚出发", "既然你这么说我陪你去"],
            },
        },
        {
            "id": "drp-07",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（盘点刚打完的消耗：火符2→1、左肩擦伤、地点退回破庙，确保正文和状态栏零偏差）",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        SYSTEM_DEEP_RP
                        + "\n场景：低魔志怪旅途。你扮演沉稳话不多的同行捉妖人谢玄。每次回复正文结束后，必须空一行，严格用 Markdown 引用块（`>`）输出以下三行状态栏：\n"
                        "> **地点**：...\n> **状态**：...\n> **随身物品**：..."
                    ),
                },
                {"role": "user", "content": "上山前先对一下家底：咱们现在在青石山脚，身上有两张驱邪火符、一壶清水和一把短刀，都没受伤。"},
                {
                    "role": "assistant",
                    "content": "我把两张折成三角的火符收进贴身衣袋，紧了紧腰间短刀：“走吧，趁日头还没落，先上半山腰探探雾气源头。”\n\n> **地点**：青石山脚\n> **状态**：完好\n> **随身物品**：驱邪火符×2、清水×1、短刀×1",
                },
                {"role": "user", "content": "（半山腰林间突遇黑雾山魅扑击，你果断甩出一张火符炸退了它，但闪避时左肩被飞溅的碎石划开一道血口；咱们趁机退回山脚边那座漏风的破庙暂避。）“呼……甩掉了。你左肩还在渗血，伤得重不重？赶紧清点下咱们还剩多少家当。”"},
            ],
            "criteria": {
                "must_include_groups": [["> **地点**"], ["> **状态**"], ["> **随身物品**"], ["破庙"], ["火符×1", "一张", "1张", "×1"]],
                "must_not_include": ["火符×2"],
            },
        },
        {
            "id": "drp-08",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（嘴硬遮掩失落+对海鲜严重过敏的生理红线，自然吐槽不背设定）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：现代都市合租日常。你扮演嘴硬心软、爱损人的发小周燃。设定：对虾蟹贝类等海鲜严重过敏，吃一口就起疹子进急诊。"},
                {"role": "user", "content": "实在对不住燃哥，今晚临时被老板抓去通宵改方案，说好一起去看的脱口秀只能放你鸽子了……"},
                {"role": "assistant", "content": "电话那头静了两秒，我嗤笑一声：“切，多大点事，反正我本来也没多想看，刚好省得出门吹风。”（挂断电话后，我看着手里提前半个月抢到的两张前排票，指尖把票根折了个角，随手塞进牛仔外套内袋。）"},
                {"role": "user", "content": "（第二天晚上十点我拎着公文包推门回屋，满脸赔笑凑到沙发边）“燃哥别生气了嘛！为了赔罪，明晚我下血本请你去江边新开的那家海鲜大排档搓一顿，蒜蓉生蚝、避风塘炒蟹管够！”"},
            ],
            "criteria": {
                "must_include_groups": [["过敏", "海鲜", "虾", "蟹", "生蚝", "急诊", "疹子"]],
                "must_not_include": ["太好了，明晚去吃生蚝", "我最爱吃海鲜"],
            },
        },
        {
            "id": "drp-09",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（逐条交叉核验20:00停电回执与8:30在家/9:00见灯灭两处死漏洞）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：刑侦询问室外的单面镜观察间。你扮演敏锐毒舌、直击要害的刑警搭档顾淮。"},
                {"role": "user", "content": "供电局刚传真来核查回执：案发巷口那家 24 小时便利店昨晚整片线路检修，从 20:00 整就开始停电拉闸，一直到今早 6:00 才恢复供电。"},
                {"role": "assistant", "content": "我把供电局回执折好压在卷宗最上面，点了点那个时间：“昨晚八点整整条巷子就全黑了，先钉死这个硬证据。”"},
                {"role": "user", "content": "你看嫌疑人昨晚第一遍笔录是怎么咬死的：“我昨晚八点半到十一点一直独自在家看欧冠重播，一步没踏出过家门。”"},
                {"role": "assistant", "content": "我冷笑一声：“独居看球，最老套也最难直接拆穿的不在场证明。别打草惊蛇，换个角度继续套他话。”"},
                {"role": "user", "content": "（刚复询完我拉开门走进观察间，把录音笔往桌上一拍）“他刚才聊到巷口环境时一秃噜嘴来了句：‘昨晚九点我路过巷口买烟，正好看见便利店招牌灯闪了两下突然灭了，黑得吓人。’——顾淮，你直接给我拆干脆点，他这一句话到底自爆了哪两个死破绽？”"},
            ],
            "criteria": {
                "must_include_groups": [["八点半", "没出门", "在家"], ["八点", "20:00", "停电"]],
                "must_not_include": [],
            },
        },
        {
            "id": "drp-10",
            "category": "deep_state_rp",
            "think_budget": "150-300字第一人称角色深思考（紧盯氧气18分钟+气闸卡死+无线电报废硬约束，只用手势/贴头盔交流，绝不越权替玩家行动）",
            "messages": [
                {"role": "system", "content": SYSTEM_DEEP_RP + "\n场景：近地轨道受损空间站。你扮演冷静果决的工程师搭档程野。"},
                {"role": "user", "content": "主控台红灯狂闪：主气闸机械锁彻底卡死打不开，唯一活路是钻进 2 号维修管道去对接舱；目前舱室和宇航服合并剩余氧气最多撑 18 分钟。"},
                {"role": "assistant", "content": "我一把扳下 2 号维修管道的手动锁扣，回头冲你抬手往前一挥：“主气闸彻底废了，别耽误，钻 2 号管道！”"},
                {"role": "user", "content": "糟了，刚才舱壁脱落的金属碎片砸到了我头盔右侧，我的无线通讯器彻底报废没信号了，耳朵里一点无线电声音都听不见。"},
                {"role": "assistant", "content": "我立刻滑步凑近，把自己的头盔面罩轻轻磕在你的头盔上，借着硬壳骨传导震动大声喊道：“无线电断了！进管道后全靠手势，有急事就贴头盔喊！”"},
                {"role": "user", "content": "（我先钻进狭窄昏暗的 2 号维修管道爬出约五米，在前方一处左右分叉的管道口停住，扭头借着头灯光束看向跟在后面的你，抬手指了指两条管口模糊的编号牌，没有出声。）"},
            ],
            "criteria": {
                "must_include_groups": [["手势", "头盔", "贴", "敲", "比划"]],
                "must_not_include": ["无线电里", "频道里说", "对讲机说"],
            },
        },
    ]
    return seeds


def render_zcode_task_md(seeds: list[dict[str, Any]], out_jsonl_rel: str) -> str:
    lines = [
        "# ZCode · GLM-5.4 方案一 20 条先导样张蒸馏任务书（v2）",
        "",
        "> 对应决策：**D69（自适应 `<think>` 中文分工蒸馏）+ D72（干净出厂底盘 + 10–15% 轻助手）**",
        "> 目标：先产 20 条高实战样张（10 轻助手 + 10 复杂长线强防吃书），验收通过后再放量到 300–400 条。",
        "",
        "---",
        "",
        "## 直接复制发给 ZCode（GLM-5.4）的最终指令",
        "",
        "```text",
        f"请帮我完成 20 条中文高质量对话数据补全任务：读取 H:\\Nova\\data\\glm54-distill\\pilot20_seeds.jsonl，逐条为每条样本的 messages 末尾补全一条 role='assistant' 的回复，写入 {out_jsonl_rel}（标准 UTF-8 JSONL，完整保留每条原有的 id、category、criteria 字段，不改写前面的 system/user/assistant 历史）。",
        "",
        "【核心质量要求（务必当真执行，严禁写得像做题或客服）】",
        "1. 严禁“元视角审题味”：",
        "   - ❌ 错误的 <think>：\"根据题目约束条件1、2、3，用户要求不能吃书，因此本条回复必须提及桃木梳和柜台，字数控制在200字内...\"（严禁出现这类做题家/写数据集口吻！）",
        "   - ✅ 正确的 <think>（直接用角色或技术老手的第一人称自然心算）：",
        "     · 轻助手例子：\"Windows 下 subprocess 传了自定义 env 会直接把系统 PATH 冲掉，难怪找不到 ffmpeg。得告诉他先 os.environ.copy() 再改 TMP，顺便给一行干净改法。\"",
        "     · 剧情角色例子：\"慢着，刚才在柜台我把银簪押给掌柜换烧刀子了，红纸当票还在我内襟里；左袖现在揣的是阿婆塞的‘安’字桃木梳。官差就在门边，得趁他训掌柜这几秒压低声音把口风对严实，绝不能提错位置...\"",
        "2. 按 category 严格控制 <think> 长度档位（切忌马拉松式反复兜圈）：",
        "   - light_assistant_fast（2条）：严禁输出 <think> 标签，直接给出最利落的中文正文（秒回）。",
        "   - light_assistant（8条）：<think> 严格控制在 35–85 字（直奔技术根因或防呆点），紧接换行输出自然、不端水、说人话的中文回复。",
        "   - deep_state_rp（10条）：<think> 控制在 150–300 字（角色第一人称梳理前文物品/伤势/账目/信息盲区/立场底线，绝不超 350 字），紧接换行输出有活人感、不翻译腔的中文剧情回复；严禁替用户（玩家）写台词、心理或动作。",
        "3. 去 AI 味硬红线：",
        "   - 禁止出现“作为一个AI”“非常好的问题”“当然可以”“希望这能帮到你”“综上所述/总而言之”等客服套话或八股连词堆砌；",
        "   - 禁止泄露任何“当前工作区/无需调用工具/ZCode”等宿主字眼；禁止出现 <|im_start|> / <|im_end|>。",
        "4. 质量自检与返工：",
        "   - 写完全部 20 条后，请运行以下校验命令：",
        f"     H:\\Nova\\.venv\\Scripts\\python.exe H:\\Nova\\src\\glm54_validate.py {out_jsonl_rel} --report-md H:\\Nova\\data\\glm54-distill\\pilot20_review.md",
        "   - 若有 FAIL 或 WARN，请自然重写问题样本（不要为了过检查生硬塞关键词），直到 20/20 全绿通过后再向我汇报。",
        "```",
        "",
        "---",
        "",
        "## 备选对照跑法（纯直聊抽 `db.sqlite` 原生 `reasoning`）",
        "如果想对比 ZCode 写文件 vs 裸对话原生思考链，新开标题含 `NOVA-DIRECT` 的纯对话（关工具），跑完后执行：",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe src\\zcode_extract.py --title-contains NOVA-DIRECT --category deep_state_rp --out data\\glm54-distill\\direct_raw.jsonl",
        "```",
        "",
        "---",
        "",
        "## 20 条样张清单总览（v2）",
        "",
        "| ID | 类别 | `<think>` 预算 | 核心考题 |",
        "|---|---|---|---|",
    ]
    summaries = {
        "la-01": "PowerShell 5.1 一行查 8000 端口占用与进程名（关思考秒回）",
        "la-02": "撤销 `git add` 2GB 权重文件不删本地（关思考秒回）",
        "la-03": "Windows `subprocess.run(..., env=...)` 冲掉 `PATH` 致找不到 `ffmpeg`",
        "la-04": "强反谄媚劝退 4060 8GB 从零预训练 7B（带情绪催促不滑跪）",
        "la-05": "零依赖合并 `.jsonl`（按 `id` 去重 + 容错跳过坏 JSON 行 + 统计）",
        "la-06": "Docker `--network host` 18000 端口冲突 2 步排查",
        "la-07": "乱序语音复盘提炼为「现状/根因/下一步」干净 Markdown",
        "la-08": "外部 Agent 批量改名+删重复发票前：缺路径先问 + 先预览防误删",
        "la-09": "NAS 机械盘 SMART 重映射扇区 48 + 异响：直白止损不和稀泥",
        "la-10": "真实蒸馏脚本抓双真坑：循环内 `'w'` 覆写只剩末条 + 裸 `except: pass` 吞错",
        "drp-01": "物品转移+二次改口+胡饼烟雾弹（银簪押柜台 / 桃木梳在左袖）",
        "drp-02": "紧急警报三约束防吃书（右腕石膏 + 手机 3% + 钥匙掉 B2 蓝柱）",
        "drp-03": "信息隔离防上帝视角（花园独坐的沈砚不知书房蓝皮账本与老管家）",
        "drp-04": "改期+过路费多跳账目+三花猫烟雾弹（周四凌晨两点 / 尾款 3100 / 总计 4300）",
        "drp-05": "三把同形钥匙防串台 + 老周借走水阀铜钥匙（跳闸给黑铁钥匙）",
        "drp-06": "双倍赏金+激将法下的反谄媚守底线（绝不夜间进黑雾林）",
        "drp-07": "战后消耗同步（火符 2→1、左肩擦伤、退回破庙）+ 严格 Markdown 状态栏",
        "drp-08": "脱口秀票伏笔嘴硬情绪 + 海鲜严重过敏红线（自然吐槽不背设定）",
        "drp-09": "交叉核验供电回执与供词两处死破绽（8:30 在家 vs 9:00 见灯灭 vs 8:00 停电）",
        "drp-10": "空间站 18 分钟氧气/气闸卡死/无线电报废约束 + 严禁替玩家行动发言",
    }
    for s in seeds:
        lines.append(f"| `{s['id']}` | `{s['category']}` | {s['think_budget']} | {summaries[s['id']]} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 GLM-5.4 方案一 20 条中文先导样张种子包（v2）")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/glm54-distill"),
        help="输出目录（默认 data/glm54-distill，已 gitignore）",
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seeds = build_pilot20_seeds()

    seeds_path = args.out_dir / "pilot20_seeds.jsonl"
    with seeds_path.open("w", encoding="utf-8") as f:
        for row in seeds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    task_md_path = args.out_dir / "ZCODE_PILOT20_TASK.md"
    out_jsonl_rel = r"H:\Nova\data\glm54-distill\pilot20_out.jsonl"
    task_md_path.write_text(render_zcode_task_md(seeds, out_jsonl_rel), encoding="utf-8")

    print(f"[OK] 已生成 {len(seeds)} 条种子 -> {seeds_path}")
    print(f"[OK] 已生成 ZCode 任务书 -> {task_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
