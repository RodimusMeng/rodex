"""Stage-local access to upstream skills and verified Prelude adaptations."""
import json
from pathlib import Path
import re

from agent_retarget.common import digest
from .program import Tool, ToolFeedbackError

LIBRARY = Path(__file__).resolve().parents[3] / "library"
DEX = LIBRARY / "dexagent" / "tool_library"
LOCAL = LIBRARY / "prelude_methods"
STAGES = frozenset(("reference.prelude", "reference.scene_completion", "reference.scene_review"))
SEED = {
    "id":"prelude:asset-capability", "name":"asset-capability", "scope":"project",
    "summary":"Object-only seating, insertion, withdrawal, upright or inverted tube, port, button access, joint travel and motion on the compiled MuJoCo scene.",
    "path":"prelude/asset-capability/SKILL.md",
    "code":"prelude/asset-capability/measure.py",
    "based_on":["dexagent:tube_seat_test","dexagent:slot_insertion_test","dexagent:articulated_joint_travel_test"],
}


WORKFLOW = (
    ("work_order", "usdcraft-authoring", "construct_mesh_asset"),
    ("author_support", "support-usdcraft-author", "construct_articulated"),
    ("compiled_inspection", "inspect-compiled-scene", "scene_qc"),
    ("functional_acceptance", "accept-compiled-scene", "support_check"),
)


_SEARCH_TERMS={'prelude:spatial-foundations': ['对齐', '标定', '世界坐标', '坐标变换', '轴向', '方向', '校准'], 'prelude:usdcraft-authoring': ['建模', '重建', '资产', '工单', '安装', '修订', '重用资产', '资产复用', '几何修订'], 'prelude:mechanism-linkage': ['机构', '机制', '机械联动', '微波炉', '开关', '锁扣', '联锁', '开门', '关门', '按钮', '按压'], 'prelude:nested-assembly': ['嵌套', '拆装', '装配', '组装', '分层', '剥离', '拔起'], 'prelude:plug-and-port': ['插头', '插口', '插座', '插孔', '接口', '插接', '插入', '拔出', '拔插', '对插', 'USB接口', 'USB插口', '插头插座'], 'prelude:support-and-spacers': ['托块', '垫块', '支撑块', '支撑面', '台面', '桌面', '挡块', '平面铺层', '高度', '台阶', '额外支撑'], 'prelude:open-vessel': ['开口', '容器', '杯口', '口沿', '内腔', '掏空', '倒出', '盛放', '烧杯'], 'prelude:axis-and-slide': ['行程', '轴向运动', '平移', '转动', '铰链', '机关', '关节', '关节行程', '旋转关节', '抽屉', '拉开', '推回', '抽屉拉开', '笔记本电脑', '剪刀', '订书机'], 'prelude:small-payload': ['独立小件', '实物夹取', '相邻块', '摆放', '夹取'], 'prelude:detachable-fit': ['盖子', '开盖', '旋盖', '拧盖', '扭转', '拧紧', '拧松', '盖合', '配合面', '分开', '分离', '瓶盖', '笔帽'], 'prelude:layered-tool-rack': ['支架', '管架', '导轨', '试管孔', '定位孔', '架孔', '孔座'], 'prelude:open-container-payload': ['倾注', '倒水', '舀', '搅拌棒', '取勺', '放勺', '取出', '搬运'], 'prelude:source-object-reset': ['初态落座', '静置', '重力落座', '初始位姿', '自由落座', '恢复初态'], 'prelude:support-usdcraft-author': ['作者修订', '证据绑定', '资产返修', '局部改装', '局部修复', '重装'], 'prelude:inspect-compiled-scene': ['组装检查', '检查', '查看', '复查', '抽查', '观察', '分析', '绑定', '物体信息', '接触面', '质量', '惯量', '摩擦'], 'prelude:accept-compiled-scene': ['交付', '验证', '功能签收', '证据引用'], 'prelude:serve-discrete-stock': ['夹钳', '木夹', '钳口', '筷子', '夹持', '单件取放', '逐件转移'], 'prelude:detachable-payload-handling': ['切开', '切分', '剥离', '分体', '工件'], 'prelude:flexible-lead-contact': ['接线', '线段净空', '软线干涉'], 'prelude:source-window-geometry': ['测量', '计算', '净空', '余隙', '扫掠', '轨迹', '相交', '碰撞', '穿透', '几何测量', '时窗', '运动时钟', '物对'], 'prelude:task-scene-physics': ['稳定性', '自由支承', '物理测量', '静置', '滑落', '倾覆', '无手积分', '位移', '失稳', '释放', '放置'], 'prelude:material-interface': ['材料面', '施力', '受力', '材料面加载', '施加载荷', '力矩', '触点', '笔尖', '力传递', '施压', '捏取', '捏持', '按动', '物面'], 'prelude:carrier-payload-response': ['容器搬运', '随动', '独立刚体承托', '具名载荷'], 'prelude:source-hand-clearance': ['手部净空', '手指干涉', '手和托板干涉', '掌部净空', '抓握', '接近路径', '指群空间'], 'prelude:source-support-access': ['承托', '支撑', '操作通道', '支撑与通道', '支撑与手部净空', '托架', '失托', '擦碰', '手与承托', '接近和撤离'], 'prelude:source-reset-fidelity': ['原始初态', '初态', '比较初态', '初态偏移', '悬空', '初始位置', '初始化', '静置偏差'], 'prelude:asset-capability': ['实际功能', '机构功能', '功能验证']}

def workflow_guidance():
    """Register starter references for every scene decision in a fresh Prelude session."""
    upstream = {
        row["name"]: "dexagent/" + row["file"]
        for row in json.loads((DEX/"index.json").read_bytes())["tools"]
    }
    return {
        "stage2": "dexagent_stage2/prompts/stage2.md",
        "spatial_foundations": {"project": "prelude/spatial-foundations/SKILL.md",
                                "when": "Side, signs, frames, scale or reuse of asymmetric parts matter."},
        "decisions": {
            phase: {"project": f"prelude/{project}/SKILL.md", "upstream_example": upstream[method]}
            for phase, project, method in WORKFLOW
        },
    }


def methods_index(session, source):
    if not source or not session.parent.is_dir():
        return []
    found=[]
    for receipt in sorted((session.parent/"prelude_methods").glob("*.json")):
        item=json.loads(receipt.read_bytes())
        if item["source"]==source:
            found.append(item)
    return found


# Basic calculations stay ordinary library code. No new stage tool or gate.
BASIC_CHECKS = {
    "prelude:source-window-geometry": ("source_node_pair.py",
        {"window_s":["<source start seconds>","<source end seconds>"],"pairs":[["<subject id>","<reference id>"]]}),
    "prelude:task-scene-physics": ("task_scene_probe.py",
        {"objects":["<working object>","<passive counterpart>"],
         "passive_window_s":["<source start seconds>","<source end seconds>"]}),
    "prelude:carrier-payload-response": ("task_scene_probe.py",
        {"objects":["<tracked carrier>","<tracked counterpart>"],"source_drive_objects":["<tracked carrier>"],
         "source_drive_window_s":["<first actual source time>","<end of relevant carry or pour>"],
         "watch_bodies":["<actual named passive body>"],"watch_relative_to":"<tracked carrier>","sample_s":0.01}),
    "prelude:source-hand-clearance": ("task_scene_probe.py",
        {"source_hand_geometry":"/inputs/geometry.npz","window_s":["<source start>","<source end>"],
         "geom_names":["<actual enabled collider name>"],"hands":["left","right"]}),
    "prelude:material-interface": ("task_scene_probe.py",
        {"objects":["<moving object>","<counterpart>"],"moving_object":"<moving object>",
         "source_time_s":"<source sample seconds>","material_site":{"point_local_m":["<x>","<y>","<z>"],"max_surface_gap_m":"<source registration uncertainty>"},
         "wrenches":[{"duration_s":"<seconds>","force_N_world":[0,0,0],"torque_Nm_world":[0,0,0]}],
         "release_s":"<source release interval seconds>"}),
    "prelude:source-support-access": ("task_scene_probe.py",
        {"bearing":{"objects":["<supported source object>"],"source_frames":["<hands-off RGB start>","<hands-off RGB end>"]},
         "access":{"source_frames":["<approach/release RGB start>","<approach/release RGB end>"],
                   "geom_names":["<installed support/obstacle collider name>"],"hands":["<source left or right>"]}}),
    "prelude:source-reset-fidelity": ("task_scene_probe.py",
        {"objects":["<source object>","<counterpart>"],"reset_only":True}),
}


PASSIVE_TIMING=('From reset use snapshot="episode_initial_state", release_s=duration_s. For source use '
                'passive_window_s=[start_s,end_s]. Two objects give motion.pair.')
SOURCE_TIMING=('Use window_s=[start_s,end_s] on the source clock and pairs=[[subject_id,reference_id]]. '
               'For a hold from reset use prelude:task-scene-physics.')


def check_import(name):
    """The same public Python entry is visible in both compact and full cards."""
    script=BASIC_CHECKS[name][0]
    function=('measure_window' if script=='source_node_pair.py' else
              'source_hand_scene_clearance' if name=='prelude:source-hand-clearance' else
              'support_and_access' if name=='prelude:source-support-access' else 'experiment')
    return 'from '+script[:-3]+' import '+function


def _scene_measurement(text):
    """A free-text cue is only a way to order existing scene tools. Never bind an object from a word."""
    q=re.sub(r'[_-]+',' ',text.casefold().strip()[:1024])
    if not q or ':' in q or q.startswith(('task/','workbench/')):return
    # Keep rules local to human reading of contacts. A handle is not a human hand.
    def has(pattern):return re.search(pattern,q)
    # A negative request is not evidence for that operation. Leave the other terms intact.
    q=re.sub(r'(?:别|不用|不必|无需|不要|避免|排除)(?:再|用|查|测|看|比较|检查|做|做过|考虑|使用|进行|算|测量|模拟){0,3}(?:原始|初态|支撑|承托|受力|施力|施压|压力|碰撞|相交|穿入|穿透|干涉|净空|载荷|落座|漂移|积分|手部|手指|手掌|手)(?:的(?:通道|路径|净空))?|\b(?:ignore|avoid|skip|exclude|not|without|instead of)\s+(?:the\s+|measuring\s+|checking\s+|using\s+)?(?:forces?|loads?|support|gravity|reset|clearance|drift|collisions?|intersections?|interference|penetrations?|initial|fingers?|hands?|wrists?)(?:\s+(?:contact|clearance|load))?\b',' ',q)
    person=re.sub(r'把手|扶手|握把|抓手|手柄|手环|松手|脱手|无手|放手|空手|handles?|handholds?',' ',q)
    hand=re.search(r'手(?:掌|部|指|腕|背|心|边|的|靠|接近|通过|撤|退|伸|和|与|离|在|碰|远|拿|物|通道)|腕指|指尖|指节|拇指|食指|掌心|掌部|人手|\b(?:hands?|wrists?|fingers?|fingertips?|thumb|palm)\b',person)
    path=has(r'靠近|接近|退出|撤出|撤离|通道|占位|可达|擦碰|碰到|挡住|堵住|经过|\b(?:path|access|reach|approach|withdrawal|clips?|clipping)\b')
    gap=has(r'净空|间隙|空隙|余隙|相交|相撞|干涉|碰撞(?!面|体|对|壁)|穿透|穿入|最近距离|间距|会不会[碰撞卡刮]|会碰到|刮到|\b(?:clearance|gaps?|interfer\w+|intersection|intersect\w*|colli\w+(?![a-z]| members?| pair| (?:body|surface))|nearest|penetrat\w+|clashes|hits?)\b')
    support=has(r'承托|托块|支撑|支架|支脚|托面|托架|支承|支点|承载|\b(?:supports?|bearings?|rests?|stands?)\b')
    passive=has(r'静置|静放|放稳|承力|放手能|放下后|下坠|下沉|滚动|滚偏|翻滚|滚了|滑落|下滑|漂移|能否稳定|是否稳定|能不能稳|会不会[倒晃滑翻]|还没碰|没[有等]*碰到|之前就|已经倒|掉了|稳定性|无手|手撤走|取用前|保持原位|\b(?:without contact|gravity|passive|unloaded|settle[ds]?|left alone|rolls?|rolling|drifts?|slips?|slides?|sags?|tips? (?:over|after|when|before)|tips on|topples?|wobbles?|stable|at rest|before (?:pickup|contact|grasp|anyone|the hand)|hands? leave|stays?|remain\w* seated)\b')
    reset=has(r'初态|初始位姿|原始姿态|前后|原姿态|交付状态|交付初态|初始化|\b(?:resets?|raw pose|initial(?:ization| pose| state)?|as delivered|before and after settling)\b')
    load=has(r'施力|施压|试拉|受力点|受力能|按压|拉力|夹紧力|加载|压下|把力传|弹簧回位|回弹|按下|撤掉外力|\b(?:appl(?:y|ying) (?:(?:a|the|an) )?(?:pull|force|load|torque|pressure)|force transfer|under (?:load|a pull)|under an axial pull|pull force|button travel|button press|after remov\w+ (?:a |the )?force|test a pull|pressing)\b')
    if has(r'距.{0,4}凸包|凸包.{0,4}距|三角面|相机|凸包|网格|碰撞对|三维重投影|\b(?:camera|meshes?|convex|triangles?|vertices|ray test|collision (?:members?|pairs?))\b'):return
    if load and not has(r'摩擦|双侧|两侧|friction|torques?|双指|无外力|没有外力'):return 'material-interface'
    if support and has(r'承托与操作净空|承托和操作净空|承托与操作通道|支撑与操作净空|\bsupport and (?:manual|operat\w+) (?:access|clearance)\b'):return 'source-support-access'
    if hand and (path or gap) and not has(r'无手|静置|重力|手撤走后|手靠近前|手接近前|\b(?:hands? leave|before (?:the )?hand|hands? off)\b'):
        both=support and has(r'同时|一起|承托和|支撑和|支承和|承载和|承托与|支撑与|调查承托|检查承托|测承托|(?:support|bearing|stability) and|both|in addition')
        return 'source-support-access' if both else 'source-hand-clearance'
    # An assembled object moving on its own during a timed hold. A recorded
    # motion or a static picture alone does not ask for a release simulation.
    unattended=(has(r'无人(?:操作|干预|触碰|碰触)|\b(?:unattended|untouched)\b')
        and has(r'交付|开场|组装|装配|初态|\b(?:assembled|delivered|initial state)\b')
        and has(r'位移|平移|转角|自行(?:松脱|脱落|移位)|\b(?:displacement|dislodg\w*|translation)\b')
        and not has(r'原片|画面|像素|视频|来源轨迹|只看|不测|无需仿真|\b(?:footage|pixels?|video|recorded motion|no simulation)\b'))
    if ((passive or unattended) and has(r'多少秒|[一二三两\d.]+\s*秒|持续|保持稳定|置于重力下|无人接触期间|取用前|\b(?:seconds?|secs?|duration|under gravity|stay supported|remain stable|before pickup|\d+(?:[.]\d+)?\s*s)\b')
            and not has(r'无需积分|不积分|不跑仿真|仅比较|只看初始|只看落座|\b(?:without (?:stepping|integration)|no (?:integration|steps)|reset only|before and after reset)\b')):
        return 'task-scene-physics'
    if reset and has(r'取用前|静放|静置|\b(?:passive|drift from)\b'):return 'task-scene-physics'
    if not hand and (gap or path and has(r'开口|导向|抽屉|孔口|\b(?:rack|guide|holder|rim|opening)\b')) and not has(r'凸包|顶点|射线|三角|三维重投影|hull|triang\w*|vertex|ray test'):
        return 'source-window-geometry'
    if reset and has(r'落座|原始|装配|对照|偏差|比较|初态|raw|compare|before and after|initialization'):return 'source-reset-fidelity'
    if has(r'落座后.+(?:歪|偏差)|重力落座前后|落座前后比较'):return 'source-reset-fidelity'
    if passive or support and has(r'放手|松手|放下|落座|承力|静止|重力|拿取前|载荷|after release|after return|let go|letting go|free|persistent|resting'):
        return 'task-scene-physics'


def _camera_choices(query,page):
    # A mark or overlay from a different camera cannot establish support height.
    text=query[:1024].casefold()
    if (':'not in query and re.search(r'相机|机位|摄像头|原片|\b(?:cameras?|images?|calibrated views?)\b',text)
        and re.search(r'高台|托面|支撑|承托|台面|标高|\b(?:support|platform|bearing|tabletop)\b',text)
        and not re.search(r'\b(?:ignore|skip|without|not|exclude|avoid)\b|不用|不要|无需|不需要|不看|忽略|排除',text)):
        relevant=re.compile(r'\b(?:camera|image|view|pixel|project\w*|triangulat\w*|extrinsic\w*|intrinsic\w*)\b|图像|相机|像素|投影|标定|校准|三角测量',re.I)
        for key in ('methods','related_methods'):
            if key in page:page[key]=[v for v in page[key] if relevant.search(v.get('title',''))]
        page['source_view']=dict(tool='inspect_calibrated_views',arguments=dict(frame_index='<original RGB array index>',reason='<feature or surface to compare>'),
            use='Use current supplied views and their calibration. Old pixels and camera matrices are not current support geometry.')
        return True

def _floating_pair_query(query):
    """True boosts placement. None excludes that remedy. False keeps ordinary ranking."""
    if re.match(r'(?:workbench|task[-_](?:tag|tags|guide|case|code|find))[:/]', query.strip()):
        return False
    q = ' '.join(re.sub(r'[_-]+', ' ', query[:1024]).split())
    # Negate only the proposed operation. Untested or missing work can still be requested.
    en = r'(?:floating (?:joint|placement|pair)s?|(?:independent|separate) (?:world )?(?:free )?(?:root|placement)s?)\b'
    zh = r'(?:浮动(?:关节|装配|连接)|独立(?:放置|世界根|根节点))(?!(?:失效|误差|故障))'
    if (re.search(r"\b(?:not|no|non|avoid|ignore|exclude|skip|never|don['’]t|cannot|without) "
                  r"(?:(?:use|using|choose|assign|install|add|switch to|use of|replace [a-z ]{1,32} with|convert [a-z ]{1,32} to) )?"
                  r"(?:an? |the |two )?(?:unforced )?"+en+r'(?! (?:measurements?|tests?|results?|implementation|yet)\b)',q)
            or re.search(en+r' (?:(?:is|are) )?(?:not (?:allowed|permitted|applicable)|prohibited|forbidden)\b',q)
            or re.search(r'(?:不要|禁止|不宜|不能|不可|不许|别|勿|不用|避免|排除|不得|不应(?:该)?|不需要|不适用|并非|不是)'
                         r'(?:把[^，。；]{1,12}?(?=改|换|设|装))?(?:再|用|使用|采用|给|加|装成|改成|改为|修改成|换成|设置|设为){0,2}(?:无载荷)?'+zh,q)
            or re.search(zh+r'(?:不要用|不适用|禁止使用)',q)):
        return None
    q = re.sub(r'\bnot (?:yet )?(?:been )?(?:tested|implemented|measured|verified|an? (?:genuine )?(?:physical )?(?:joint|spring|hinge))\b'
               r'|(?:不是|排除|禁止)(?:铰链|牵引)', ' ', q)
    if re.search(r'\b(?:hinge\w*|prismatic|revolute|spring\w*|tether\w*|cutting|shear\w*|weld\w*|exclude|avoid|ignore|not|never)\b'
                 r'|铰链?|转轴|弹簧|牵引|剪切|剪开|焊接|不要|排除|不适用|不可独立|不能独立', q):
        return False
    if re.search(r'\b'+en+
                 r'|浮动(?:关节|连接|装配)|独立(?:放置|(?:世界)?根(?:节点|刚体)?)', q):
        return True
    if re.search(r'\bindependently moving (?:\w+ ){0,2}(?:parts|pieces|portions|halves|members)\b'
                 r'|(?:两|双|各|分别|彼此|双方|二者).{0,10}独立(?:运动|放置)', q):
        return True
    pair = re.search(r'\b(?:pair|parent|partner|halves|other half|members)\b|另一半|两半|两瓣|对件|父件|子件|二者', q)
    separated = re.search(r'\b(?:detached|separated|after (?:release|separation)|without contact|no contact)\b'
                          r'|分离后|脱离后|解除接触|无接触|没有接触', q)
    drift = re.search(r'\b(?:drift\w*|follow\w*|accelerat\w*)\b|漂移|飘移|跟动|联动|带动|加速', q)
    return bool(pair and separated and drift)


def _placement_example(session):
    """Describe only the installer actually exposed to this owner, including a resumed one."""
    try:
        table = json.loads((Path(session) / "TOOLS.json").read_bytes())
        schema, = [row['arguments'] for row in table if row['name'] == 'prepare_completed_scene']
        recovery = schema['properties']['authored_physics_recovery']
        if recovery['properties']['independent_placement']['type'] != 'boolean':
            return
        args = dict(parent_scene_handle='<selected installed parent>', registration_handles=[],
                    stationary_evidence_frames=[], collision_candidate_handles=[],
                    reason='<why this is an unforced placement, not a physical joint>',
                    authored_physics_recovery=dict(object_id='<authored assembly ID>', independent_placement=True))
        for spec, values in ((schema, args), (recovery, args['authored_physics_recovery'])):
            if not set(spec['required']) <= values.keys() <= spec['properties'].keys():
                return
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return
    return dict(tool='prepare_completed_scene', arguments=args)

def _scene_choices(query,page):
    """Reuse the frozen built-in template. No task search, method scan or new role step."""
    if _camera_choices(query,page):return
    kind=_scene_measurement(query)
    from .library_index import builtins,merge,_scene_question
    topic=_scene_question(query)
    first=(page.get('methods') or [{}])[0]
    matched=set(first.get('matched_tags',()))
    specific=(topic and first.get('kind')=='script' and first.get('tool')=='run_case_skill'
              and any(t.startswith('object-name:')for t in matched)
              and all(k+':'+v in matched for k,v in topic))
    if not kind:return first['name'] if specific else None
    name='prelude:'+kind
    card=next((entry for entry in builtins()if entry['name']==name),None)
    if card is None:return
    for key in ('key','cases'):card.pop(key,None)
    card.update(tool='run_case_skill',layer='general')
    # Keep case-specific scripts, source observations and raw tag browsing available.
    rest=page.get('methods',[])
    if name in ('prelude:source-window-geometry','prelude:source-reset-fidelity','prelude:task-scene-physics'):
        rest=[m for m in rest if m.get('name')not in ('prelude:source-hand-clearance','prelude:source-support-access')]
    best=next((m for m in rest if m.get('name')==name and m.get('request')),card)
    # The owner may have bound only the scene, or the objects as well.
    # Replace just the unfilled source-window template, never explicit times.
    packet=best.get('request') or {}
    if (name=='prelude:task-scene-physics' and set(packet)=={'objects','passive_window_s'}
            and packet['passive_window_s']==BASIC_CHECKS[name][1]['passive_window_s'] and re.search(
            r'从.{0,6}(?:交付|装配|初态|起始|初始化)|最初|首.{0,3}秒|前.{0,3}秒|\b(?:from (?:the )?(?:delivered |installed )?(?:initialization|start|initial state)|first second|from reset)\b',query,re.I)):
        # release_s by itself measures from the delivered assembly. passive_window_s
        # instead selects a source instant and overrides release_s inside experiment().
        objects=packet['objects']
        if objects==BASIC_CHECKS[name][1]['objects']:objects=['<object ID>']
        best=dict(best,request=dict(objects=objects,snapshot='episode_initial_state',release_s='<duration_s>'),
            when=PASSIVE_TIMING)
    # Keep the general check accessible after a verified operation-specific script.
    if specific and kind in ('source-reset-fidelity','source-window-geometry'):
        page['methods']=merge([first,best],rest,4)
        return first['name']
    page['methods']=merge([best],rest,4)
    return name


def run_scene_check(workbench, name, scene_handle, request, reason, wait_s, input_handles=()):
    """Run an installed calculation against one explicitly selected scene."""
    if not scene_handle or not isinstance(request, dict):
        raise ToolFeedbackError('Select a scene_handle and supply the measurement request object.')
    from .library_prelude_parameters import check_scene_times
    check_scene_times(request)
    script, _ = BASIC_CHECKS[name]
    if name == 'prelude:source-window-geometry' and 'pairs' in request:
        raw_pairs = request['pairs']
        if not isinstance(raw_pairs, list) or not raw_pairs:
            raise ToolFeedbackError('Supply pairs as [[subject_id, reference_id], ...] from the source card.')
        pairs = []
        for pair in raw_pairs:
            if isinstance(pair, dict) and set(pair) == {'subject', 'reference'}:
                pair = [pair['subject'], pair['reference']]
            if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(role, str) or not role for role in pair):
                raise ToolFeedbackError('Each pair needs an actual subject ID and reference ID.')
            pairs.append(pair)
        request = dict(request, pairs=pairs)
    paths = ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json', 'ASSETS.json', 'prelude_source_motion.npz')
    outputs = ['measurement.json']
    if name in ('prelude:source-support-access','prelude:source-hand-clearance'):
        bound = workbench.scene_inputs(scene_handle)
        hand = 'prelude_source_hand_geometry.npz'
        clock = 'prelude_source_hand_clock.npz'
        if hand not in bound or clock not in bound:
            raise ToolFeedbackError('This scene has no sealed source hand measurements. Use the registered material/path queries with original RGB.')
        input_handles = list(dict.fromkeys([*input_handles,hand,clock]))
        source = dict(source_hand_geometry='/inputs/'+hand, source_hand_clock='/inputs/'+clock)
        if name == 'prelude:source-support-access':
            if not isinstance(request.get('bearing'),dict) or not isinstance(request.get('access'),dict):
                raise ToolFeedbackError('Provide a bearing interval and an access interval for the same scene.')
            request = dict(request,access=dict(request['access'],**source),task_card='/inputs/task_card.json')
            outputs.append('measurement.access.npz')
        else:
            request = dict(request,**source)
    if script == 'task_scene_probe.py':
        outputs.append('measurement.npz')
    argv = ['python', '/project/library/prelude_methods/asset-capability/'+script,
            *['/inputs/'+name for name in paths], json.dumps(request, ensure_ascii=False, allow_nan=False),
            '/result/measurement.json']
    return workbench.run(argv=argv, input_handles=list(input_handles), code_files=[], scene_handle=scene_handle,
                         declared_outputs=outputs, reason=reason, wait_s=wait_s)


def basic_check_cards(workbench=None, *, typed_scene_checks=False, _inputs=None, _reset_request=None):
    available = _inputs if _inputs is not None else (getattr(workbench,'named_inputs',workbench.inputs)() if workbench is not None else {})
    names = ('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json')
    scene_bound = workbench is not None and getattr(workbench, 'scene_inputs', None) is not None
    baseline = ('compiled_model.mjb','compiled_INITIALIZATION.npz','BINDINGS.json','ASSETS.json')
    groups=[]
    if all(k in available for k in baseline) and len({available[k][0].parent for k in baseline})==1:
        track='CANONICAL_SOURCE.npz' if 'CANONICAL_SOURCE.npz' in available else 'motion.npz'
        if track in available:groups.append(('current compiled',(*baseline,track)))
    for key in available:
        if key.startswith('candidate_') and key.endswith('_model.mjb'):
            prefix=key[:-len('model.mjb')]
            handles=tuple(prefix+n for n in names)
            track=prefix+'CANONICAL_SOURCE.npz' if prefix+'CANONICAL_SOURCE.npz' in available else 'motion.npz'
            if all(k in available for k in (*handles,track)):groups.append((prefix.rstrip('_'),(*handles,track)))
    out={}
    for ident,(script,example) in BASIC_CHECKS.items():
        if ident=='prelude:task-scene-physics' and _reset_request:
            example=_reset_request
        if scene_bound and typed_scene_checks and ident=='prelude:source-hand-clearance':
            example={k:v for k,v in example.items() if k not in ('source_hand_geometry','source_hand_clock')}
        card=dict(method=ident,read_path='prelude/asset-capability/SKILL.md',script='/project/library/prelude_methods/asset-capability/'+script,request_example=example,
                  note='Fill current source roles and numeric times/wrenches. Output is measurement, not automatic signoff. Use current candidate only.')
        if ident=='prelude:task-scene-physics':
            card['note']=PASSIVE_TIMING+' With objects=[subject_id,reference_id], read motion.pair.final and peak (position_mm, rotation_deg) relative to the start, loaded_samples against motion.samples, and final_normal_force_N. The full rows are in measurement.json.'
            card['from_reset']=dict(objects=['<object ID>'],snapshot='episode_initial_state',release_s='<duration seconds>')
        if ident=='prelude:source-window-geometry':
            card['note']=SOURCE_TIMING+' To sweep other obstacles substitute primary and secondary ID lists for pairs.'
        if scene_bound:
            card['python_import'] = check_import(ident)
            inputs = []
            arguments = dict(scene_handle='<your selected installed scene_handle>',
                             input_handles=inputs, reason='Measure current task capability', wait_s=30)
            if typed_scene_checks:
                card['invocation'] = dict(tool='run_case_skill', arguments=dict(arguments, name=ident, request=example))
            else:
                paths = [*names, 'prelude_source_motion.npz']
                card['invocation'] = dict(tool='run_case_command', arguments=dict(arguments,
                    argv=['python', card['script'], *['/inputs/' + name for name in paths],
                          json.dumps(example, ensure_ascii=False), '/result/measurement.json'],
                    code_files=[], declared_outputs=['measurement.json'] +
                    (['measurement.npz'] if script == 'task_scene_probe.py' else [])))
        elif groups and ident!='prelude:source-support-access' and (ident!='prelude:source-hand-clearance' or 'geometry.npz' in available):
            label,handles=groups[-1]
            card['invocation']=dict(tool='run_case_command',arguments=dict(argv=['python',card['script'],*['/inputs/'+x for x in handles],json.dumps(example,ensure_ascii=False),'/result/measurement.json'],input_handles=list(handles)+(['task_card.json'] if 'task_card.json' in available else [])+(['geometry.npz'] if ident=='prelude:source-hand-clearance' else []),code_files=[],reason='Measure current task capability',wait_s=30,declared_outputs=['measurement.json']+(['measurement.npz'] if script=='task_scene_probe.py' else [])),candidate=label)
            card['other_mounted_candidates']=[name for name,_ in groups[:-1]]
        else:card['prepare']=dict(tool='mount_scene_candidate',arguments={},note='Choose the actual compiled scene, then search this method again; no guessed mount names.')
        out[ident]=card
    return out


def tools(session, source, workbench=None, *, project_methods=False, task_experiences=False, typed_scene_checks=False):
    def primitives():
        index=json.loads((DEX/"index.json").read_bytes())
        stage2 = [{
            "id":"dexagent:stage2_scene_reconstruction", "name":"stage2_scene_reconstruction",
            "scope":"upstream", "category":"Object Reconstruction",
            "summary":"DexAgent Stage 2 construction, work order inputs, assembly, scale, initial pose, appearance and functional verification planning.",
            "path":"dexagent_stage2/prompts/stage2.md",
        }]
        return stage2 + [{
            "id":"dexagent:"+entry["name"], "name":entry["name"], "scope":"upstream",
            "summary":entry["summary"],"path":"dexagent/"+entry["file"],
            "entrypoint":entry.get("entrypoint"),"requirements":entry.get("requirements",[]),
            "category":entry.get("category",""),"tags":entry.get("tags",[]),
        } for entry in index["tools"]]

    def search(query="", limit=12, scope="all"):
        query = query.lower()
        keys = set(re.findall(r"[a-z0-9_]+", query))
        phrases = set(re.findall(r"[\u3400-\u9fff]+", query))
        rows=[]
        catalogue=LOCAL/'index.json'
        project=json.loads(catalogue.read_bytes()) if catalogue.is_file() else []
        projects=[*methods_index(session,source),*project,SEED]
        known={r['id'] for r in projects}
        labels={
            'prelude:source-window-geometry':'Registered source GT clearance geometry contact path supported counterpart window.',
            'prelude:source-support-access':'Source bearing and support, same candidate, operating path and hand clearance, source RGB frames.',
            'prelude:task-scene-physics':'No-hand passive stability duration source initial support rack seat load, containment and release.',
            'prelude:carrier-payload-response':'A distinct rigid workpiece carried in a bowl or container. Track named bodies, physical support and contact through movement.',
            'prelude:source-hand-clearance':'Source human joints against actual named collision geometry including untracked inferred supports, diagnostic sweep and signed clearance on source clock.',
            'prelude:material-interface':'Actual source material point collision handle attachment grip force transmission, mechanism direct joint isolation versus interface.',
            'prelude:source-reset-fidelity':'Compare original source initial, settled, delivered pose GT drift rotation penetration support.'}
        for ident,summary in labels.items():
            if ident not in known:projects.append(dict(id=ident,name=ident.split(':')[1],scope='project',summary=summary,path='prelude/asset-capability/SKILL.md',code='prelude/asset-capability/'+BASIC_CHECKS[ident][0]))
        for row in projects:
            if row['id'] in BASIC_CHECKS:row['path']='prelude/asset-capability/SKILL.md'
            if row['id']=='prelude:source-support-access':
                row['aliases']=list(dict.fromkeys([*row.get('aliases',()),'承托与操作净空','支撑与手部净空','同版承托','源手通道']))
        float_query = project_methods and _floating_pair_query(query)
        if project_methods:
            from .workbench_learning import promotion_methods
            from .library_index import browsing
            for name,(_,record) in browsing(promotion_methods()).items():
                if record.get('source_job',{}).get('stage')!='reference.scene_completion':continue
                if float_query is None and record['name']=='separate-unforced-floating-placement':continue
                projects.append(dict(id=name,name=record['name'],scope='project',
                    summary=record['applicability'],path='workbench/'+record['id']+'/SKILL.md',
                    next_tool='read_prelude_skill',arguments=dict(path=name),has_executable=bool(record.get('code'))))
        for row in [*projects,*primitives()]:
            if scope != "all" and row["scope"] != scope:
                continue
            words=set(re.findall(r"[a-z0-9_]+"," ".join((row.get("name",""),row.get("summary","")," ".join(map(str,row.get("tags",[]))))).lower()))
            aliases = (*row.get("aliases", ()),*_SEARCH_TERMS.get(row["id"], ()))
            alias_words=set(re.findall(r"[a-z0-9_]+"," ".join(aliases).lower()))
            words |= alias_words
            matches = sum(any(alias in phrase or phrase in alias for alias in aliases)
                          for phrase in phrases)
            exact=bool(query.strip() in aliases or query.strip()==row.get('id') or query.strip()==row.get('name'))
            score = len(keys & words) + matches + (2 if exact else 0)
            if float_query and row['id'].startswith('workbench:') and row['name']=='separate-unforced-floating-placement':
                score = max(score, len(keys) + len(phrases) + 1)
            if score or not (keys or phrases):
                rows.append((score,row))
        # Same-source provenance is useful, but not a substitute for relevance.
        rows.sort(key=lambda x:(-x[0],{"same_source":0,"project":1,"upstream":2}[x[1]["scope"]],x[1]["id"]))
        if task_experiences and scope in ('all','project'):
            from .task_experience import search as task_search
            from .library_language import lookup_name
            address=lookup_name(query)
            tagged=address.startswith('task-tag:')
            if tagged:
                # Strict AND and layer filters use the same stage-local reader.
                # An exact empty tag page must not fall through to fuzzy results.
                from .task_experience import read as task_read
                try:task_hits=task_read(address,route='prelude')
                except ValueError as exc:raise ToolFeedbackError(str(exc)) from exc
            else:
                task_hits=task_search(query,limit=min(3,limit),route='prelude',_explicit=True)
            exact=tagged or task_hits.get('matched_method_title')
            selected=_scene_choices(query,task_hits) if typed_scene_checks and not exact else None
            matched_guides=task_hits.get('active_guides',[])
            preferred={m for g in matched_guides for m in g.get('preferred_methods',[])}
            retired={r['method'] for g in matched_guides for r in g.get('retired_for_this_family',[])}-preferred
            rows=[(score,row) for score,row in rows if row['id'] not in retired]
            if selected:
                if not any(r['id']==selected for _,r in rows):
                    rows.extend((0,r) for r in projects if r['id']==selected and r['scope']=='project' and selected not in retired)
                if selected in ('prelude:source-window-geometry','prelude:source-reset-fidelity','prelude:task-scene-physics'):
                    rows=[pair for pair in rows if pair[1]['id'] not in ('prelude:source-hand-clearance','prelude:source-support-access')]
            known={r['id'] for _,r in rows}
            # Explicit scoped guide methods may be relevant even if their short title
            # does not repeat the query. Keep exact old IDs readable.
            rows.extend((0,r) for r in projects if r['id'] in preferred-known and r['id'] not in retired)
            rows.sort(key=lambda v:(v[1]['id']!=selected,v[1]['id'] not in preferred,-v[0],{"same_source":0,"project":1,"upstream":2}[v[1]['scope']],v[1]['id']))
            if exact:
                order=[m['name'] for m in task_hits.get('methods',()) if m.get('tool')=='run_case_skill']
                if tagged:rows=[]
                known={r['id'] for _,r in rows}
                rows.extend((0,r) for r in projects if r['id'] in order and r['id'] not in known|retired)
                rows.sort(key=lambda pair:order.index(pair[1]['id']) if pair[1]['id'] in order else len(order))
        else:task_hits=None
        known_inputs=getattr(workbench,'named_inputs',workbench.inputs)() if workbench is not None else {}
        # Keep the direct invocation and the selected compact card on one clock.
        reset=None
        if task_hits is not None and selected=='prelude:task-scene-physics':
            req=task_hits['methods'][0]['request']
            if req.get('snapshot')=='episode_initial_state':reset=req
        cards=basic_check_cards(workbench,typed_scene_checks=typed_scene_checks,_inputs=known_inputs,_reset_request=reset)
        if task_hits is not None:
            from .library_index import scoped_inputs
            scoped_inputs(task_hits,inputs=known_inputs)
        def disclose(row):
            value=dict(row)
            if row['id'] in cards:value['direct_check']=cards[row['id']]
            if workbench is not None and row['scope'] == 'same_source' and row.get('input_handles'):
                arguments = dict(method=row['id'], input_handles=row['input_handles'],
                                 reason='Recheck the retained method on the chosen inputs')
                if getattr(workbench, 'scene_inputs', None) is not None:
                    arguments['scene_handle'] = '<your selected installed scene_handle>'
                value['invocation'] = dict(tool='run_verified_prelude_skill', arguments=arguments)
            if workbench is not None and row['id'].startswith('workbench:'):
                try:
                    from .workbench_learning import read_project_skill
                    from .library_index import project_page
                    _,invocation=project_page(read_project_skill(row['id'],1),known_inputs)
                    if invocation:
                        value['invocation']=invocation
                        if invocation.get('tool')=='run_case_skill':value['has_executable']=True
                except (OSError,ValueError,KeyError,TypeError,RuntimeError):pass
            return value
        result={"upstream_commit":(DEX.parent/"UPSTREAM_COMMIT").read_text().strip(),
                "matches":[disclose(row) for _,row in rows[:limit]],
                "note":"Check model bindings and task before adapting an upstream fixture or a project method."}
        if task_hits is not None:
            result['task_experience']=task_hits
            if project_methods and typed_scene_checks and (exact or ':' not in query) and query.strip():
                from .library_terms import SCENE_SUBJECTS
                # These rows already passed the verifier in Index.render. Reuse the
                # same semantic choices and opening address, not a second lookup.
                topics=[];seen=set()
                for method in task_hits.get('methods',()):
                    if method.get('kind')!='script' or method.get('tool')!='run_case_skill':continue
                    if not exact and method.get('name')!=selected and not any(t.startswith('subject:') and t[8:] in SCENE_SUBJECTS for t in method.get('matched_tags',())):continue
                    name=method['name'];op=method.get('open')or{}
                    aliases={name,*method.get('skills',()),*method.get('codes',())}
                    if aliases&(retired|seen) or op.get('tool')!='read_prelude_skill':continue
                    fields=method.get('select')or[]
                    if any(f!='scene_handle' and not f.startswith('request.') for f in fields):continue
                    args=dict(name=name,reason='Apply the retained method to the current inputs',wait_s=30)
                    if 'scene_handle' in fields:args['scene_handle']='<current scene_handle>'
                    if method.get('request'):args['request']=method['request']
                    topics.append(dict(id=name,name=method['title'],scope='project',
                        summary=method.get('when',''),limit=method.get('limit',''),quality=method.get('quality'),
                        next_tool=op['tool'],arguments=op['arguments'],has_executable=True,
                        invocation=dict(tool='run_case_skill',arguments=args),
                        **{k:method[k] for k in ('model_names','rename','adapt','other_model_names','case','matched_tags','layer') if k in method}))
                    seen.update(aliases)
                if topics:
                    keep=[r for r in result['matches'] if r['id']not in seen]
                    priority=[r for r in keep if r['id']==selected or r['scope']=='same_source' or r['id']in preferred]
                    combined=priority+topics+[r for r in keep if r not in priority]
                    if exact:combined.sort(key=lambda r:order.index(r['id']) if r['id'] in order else len(order))
                    result['matches']=combined[:limit]
            result['family_methods']=[disclose(row) for _,row in rows if row['id'] in preferred][:3]
            if project_methods and not any(k in ('method-group','case') for k,_ in task_hits.get('filters',())):
                ids=[m['id'] for m in result['matches'] if m['id'].startswith(('workbench:','task-code:'))]
                if ids:
                    from .library_index import method_expansions
                    groups=method_expansions(ids)
                    for m in result['matches']:
                        if m['id'] in groups:m.update(groups[m['id']])
        return result

    def read(path,start=1,lines=100):
        from .library_language import lookup_name
        if task_experiences:path=lookup_name(path)
        if task_experiences and path.startswith('details:prelude:'):path=path.removeprefix('details:')
        if task_experiences and workbench is not None and path in BASIC_CHECKS:
            card=basic_check_cards(workbench,typed_scene_checks=typed_scene_checks)[path]
            if card.get('other_mounted_candidates'):
                card.pop('invocation',None)
                card['choose_scene']=[*card.pop('other_mounted_candidates'),card.pop('candidate')]
            return dict(card,name=path)
        if path.startswith('workbench:'):path='workbench/'+path[len('workbench:'):]
        if path.startswith('workbench/') and '/' not in path[10:]:path+='/SKILL.md'
        if task_experiences and (path=='task-tags' or path.startswith(('task-tags:','task-case:','task-guide:','task-code:','task-tag:','task-find:'))):
            from .task_experience import read as read_task
            try:
                value=read_task(path,route='prelude',start=start)
                if path.startswith('task-code:'):
                    from .library_jobs import method_view
                    value=method_view(value)
                    if start==1 and value.get('reuse_entry') and not value.get('historical_scope'):
                        from .library_prelude_choices import describe_names
                        from .library_jobs import load
                        spec=load(path)
                        if spec:describe_names(value['reuse_entry']['binding'],spec,arguments=value['reuse_entry']['arguments'])
                from .library_index import scoped_inputs
                if typed_scene_checks and start==1 and path.startswith('task-find:') and not value.get('matched_method_title'):
                    _scene_choices(path.partition(':')[2],value)
                known_inputs=scoped_inputs(value,workbench)
                if path.startswith('task-guide:'):
                    from .library_index import unique_names, projection
                    from .library_index import record_allowed
                    if value.get('status')=='historical_exact_guide' or not record_allowed(value['record'].get('origin',{})):
                        return value
                    methods=unique_names(value.get('scope',value['record']['guide']).get('preferred_methods',[]),projection())
                    if known_inputs is None:
                        known_inputs=getattr(workbench,'named_inputs',workbench.inputs)() if workbench is not None else {}
                    cards=basic_check_cards(workbench, typed_scene_checks=typed_scene_checks,_inputs=known_inputs)
                    entries=[]
                    for name in methods:
                        if name in cards:entries.append(cards[name]);continue
                        if name.startswith('workbench:') and workbench is not None:
                            try:
                                from .workbench_learning import read_project_skill
                                from .library_index import project_page
                                _,invocation=project_page(read_project_skill(name,1),known_inputs)
                                entries.append(dict(name=name,open=dict(tool='read_prelude_skill',arguments=dict(path='workbench/'+name.removeprefix('workbench:')+'/SKILL.md')),invocation=invocation))
                            except (OSError,ValueError,KeyError,TypeError,RuntimeError):continue
                    value['available_methods']=entries
                return value
            except ValueError as error:raise ToolFeedbackError(str(error)) from error
        relative=Path(path)
        if relative.is_absolute() or len(relative.parts)<2 or '..' in relative.parts:
            raise ToolFeedbackError("Use a path returned by search_prelude_skills.")
        prefix,*components=relative.parts
        roots={"dexagent":DEX,"dexagent_stage2":DEX.parent/"stage2_scene_reconstruction","prelude":LOCAL}
        if prefix=="case":
            case_methods={row["id"].removeprefix("case:"):row for row in methods_index(session,source)}
            name,*rest=components
            info=case_methods.get(name)
            lookup="/".join(rest)
            if not info or lookup not in info["code"]:
                raise ToolFeedbackError("Use a code path listed for this signed case method.")
            entry=info["code"][lookup]
            candidate=Path(entry["path"])
            if digest(candidate)!=entry["sha256"]:
                raise ToolFeedbackError("The archived code changed.")
            mount=None
        elif prefix=='workbench' and project_methods:
            from .workbench_learning import promotion_methods, _promotion_files
            name,*rest=components
            from .library_jobs import exact
            pair=exact('workbench:'+name)
            if pair is None:
                raise ToolFeedbackError('Choose a published project method.')
            folder,record=pair
            skill,scripts=_promotion_files(folder,record)
            lookup='/'.join(rest)
            candidate=skill if lookup=='SKILL.md' else scripts.get(lookup.removeprefix('scripts/'))
            if not candidate and lookup!='SKILL.md' and (record.get('source_job',{}).get('job') or record.get('source_job',{}).get('tool_evidence')):
                from .workbench_learning import published_code
                from .library_jobs import _measurement_revision
                method='workbench:'+name
                filename=lookup.removeprefix('scripts/')
                if _measurement_revision((record.get('source_job') or {}).get('job')):
                    method=method+'/'+filename
                scripts,_=published_code(method)
                candidate=scripts.get(filename)
            if candidate is None:raise ToolFeedbackError('Choose the verified method or a named script.')
            mount=None
        elif prefix in roots:
            folder=roots[prefix].resolve()
            candidate=folder.joinpath(*components).resolve()
            if not candidate.is_relative_to(folder) or not candidate.is_file():
                raise ToolFeedbackError("Unknown skill or source dependency.")
            mount="/project/library/"+candidate.relative_to(LIBRARY).as_posix()
        else:
            raise ToolFeedbackError("Use a known skill path.")
        if candidate.suffix not in (".py",".md",".json",".txt"):
            raise ToolFeedbackError("Read the skill text, code or manifest.")
        content=candidate.read_text().splitlines()
        page={"path":path,"workbench_path":mount,"sha256":digest(candidate),"line_count":len(content),
              "content":"\n".join(content[start-1:start-1+lines])}
        if project_methods and prefix=='workbench' and lookup=='SKILL.md':
            method='workbench:'+name
            from .library_prelude_scope import HISTORICAL_MATERIAL, MATERIAL_NOTE
            if method in HISTORICAL_MATERIAL:
                page['historical_scope']=MATERIAL_NOTE
            if any((record.get('source_job')or{}).get(k) for k in ('tool_evidence','job')):
                from .library_jobs import describe_source_entry
                describe_source_entry(page,method)
            evidence = (record.get('source_job') or {}).get('tool_evidence') or {}
            if (start == 1 and typed_scene_checks and not scripts and not page.get('historical_scope')
                    and (page.get('reuse_scope') or {}).get('quality') != 'reference'
                    and evidence.get('tool_name') == 'prepare_completed_scene'
                    and 'floating placement' in page['content']
                    and re.search(r'\bindependent_placement\b|\bworld free roots?\b', page['content'])):
                example = _placement_example(session)
                if example:
                    page['invocation'] = example
            visible=scripts
            current=None
            if (record.get('source_job') or {}).get('job') or (record.get('source_job') or {}).get('tool_evidence'):
                # An inline method may have a virtual script instead of a historical file.
                from .library_jobs import from_skill, single_source, offer
                retained=from_skill(method,pair)
                if retained:
                    from .library_jobs import _measurement, measurement_note, ROLE
                    view=single_source(retained)
                    current=_measurement(view,ROLE)
                    visible=current or view['files']
                    if start==1 and (page.get('reuse_scope')or{}).get('quality')!='reference':
                        from .library_prelude_choices import describe_names
                        page['reuse_entry']=offer(retained,brief=True)
                        if current:measurement_note(page['reuse_entry']['binding'],view,current)
                        describe_names(page['reuse_entry']['binding'],retained,arguments=page['reuse_entry']['arguments'])
            if visible:
                page['read_code']=[method] if current else [method+'/'+filename for filename in sorted(visible)]
                page['code_files']=[method]
        if page.get('reuse_entry'):
            from .library_index import scoped_inputs
            scoped_inputs(page,workbench)
        return page

    text={"type":"string"}
    integer=lambda hi:{"type":"integer","minimum":1,"maximum":hi}
    result={"type":"object"}
    from .library_policy import lookup_note
    result_tools=[
        Tool("search_prelude_skills","Search the complete DexAgent reference and verified project/case methods. Use object and operation terms or known local-language labels." + (" Also returns authored task experiences and family guides; search physical analogies and open exact records." if task_experiences else ""),
             search,{"type":"object","properties":{"query":text,"limit":integer(32),
                     "scope":{"type":"string","enum":["all","upstream","project","same_source"]}},
                     "additionalProperties":False},result),
        Tool("read_prelude_skill",(lookup_note()+" " if task_experiences else "")+"Read original or adapted skill code in bounded pages. Returned workbench paths can be executed or imported inside the case sandbox." + (" Read task-case/task-guide/task-code paths returned by search. Use task-tags or task-tag/<facet>:<value> for the shared flexible labels; task-find/<question> searches task families." if task_experiences else ""),
             read,{"type":"object","properties":{"path":text,"start":integer(200000),"lines":integer(180)},"required":["path"],"additionalProperties":False},result),
    ]
    if workbench is None:
        return result_tools

    def run_approved(method, input_handles, reason, scene_handle=None):
        known={row["id"]:row for row in methods_index(session,source)}
        if method not in known:
            raise ToolFeedbackError("Choose an approved case method for this exact source.")
        entry=known[method]
        required=entry.get("input_handles")
        if required is None:
            raise ToolFeedbackError("This earlier method supports source inspection. Re-register its verified job to enable direct reuse.")
        if set(input_handles)!=set(required):
            raise ToolFeedbackError("Supply the exact handles of the archived method: "+", ".join(required))
        scripts={}
        for name,ref in entry["code"].items():
            path=Path(ref["path"])
            if digest(path)!=ref["sha256"]:
                raise ToolFeedbackError("Archived method code changed.")
            scripts[name]=path
        retained = {}
        if scene_handle is not None:
            if workbench.scene_inputs is None:
                raise ToolFeedbackError('This workbench cannot bind a selected scene.')
            input_handles, retained, _ = workbench.bind_scene_inputs(
                scene_handle, entry['argv'], scripts, input_handles, {}, {}, {})
        current = dict(workbench.inputs(), **retained)
        try:
            signatures={name:digest(current[name][0]) for name in input_handles}
        except KeyError as e:
            raise ToolFeedbackError("Requested handle is absent in the current scene workbench.") from e
        if any(signatures[name] != receipt['sha256'] for name, (_, receipt) in retained.items()):
            raise ToolFeedbackError('The selected scene input changed.')
        if signatures==entry["input_sha256"]:
            return {"status":"already_verified","verification":entry["workbench_job"],
                    "method":method,"applicability":entry["applicability"]}
        return workbench.launch(entry["argv"],input_handles,scripts,reason,entry["timeout_s"],0,None,
                                 expected_input_digests=signatures,declared_outputs=entry["declared_outputs"],
                                 retained_inputs=retained, scene_handle=scene_handle)

    result_tools.append(
        Tool("run_verified_prelude_skill","Re-use an approved same-source method. Identical inputs return its original receipt. Changed current inputs run the saved code for rechecking.",
             run_approved,{"type":"object","properties":{"method":text,"input_handles":{"type":"array","items":text,"uniqueItems":True,"maxItems":48},
             "reason":text,"scene_handle":text},"required":["method","input_handles","reason"],
             "additionalProperties":False},result))
    return result_tools


def promote(session, source, prepared, *, source_card=None):
    """Keep an authored replacement only when its job used the accepted scene, for this source."""
    from .case_workbench import CaseWorkbench, relative_path
    from .prelude_delivery import dump,bind

    inventory=session/"CASE_SKILLS.json"
    if not source or not inventory.is_file():
        return []
    scene_digests = {name: digest(prepared/name) for name in ('model.mjb', 'INITIALIZATION.npz')}
    bindings = prepared/'BINDINGS.json'
    if bindings.is_file():
        scene_digests['BINDINGS.json'] = digest(bindings)
    if source_card is not None:
        if bind(source_card['path']) != source_card:
            raise ToolFeedbackError('The accepted Prelude source card changed.')
        scene_digests['task_card.json'] = source_card['sha256']
    approved=[]
    project_index=json.loads((LOCAL/'index.json').read_bytes())
    project_ids={SEED['id'], *(row['id'] for row in project_index)}
    bench=CaseWorkbench(session,lambda:{},lambda:{},lambda:{})
    for name,versions in json.loads(inventory.read_bytes()).items():
        item=versions[-1]
        refs=[r for r in item["source_refs"] if r.startswith("dexagent:") or r in project_ids]
        command=item.get("command")
        if not command:
            continue
        try:
            request, scripts, witness = bench.reviewed_command(command['job'])
            if witness != command or request.get('installed_prelude_check'):
                continue
            modern = bool(request.get('scene_handle')) or 'model.mjb' in request['inputs']
            if modern and not {'BINDINGS.json', 'task_card.json'} <= scene_digests.keys():
                continue
            if not modern and not refs:
                continue
            required = scene_digests if modern else {key: scene_digests[key] for key in ('model.mjb', 'INITIALIZATION.npz')}
            inputs = {}
            for name, signature in required.items():
                for handle, snapshot in request['inputs'].items():
                    alias = handle in (name, 'compiled_' + name)
                    alias = alias or (handle.startswith('candidate_') and handle.endswith('_' + name))
                    if alias and snapshot.get('sha256') == signature:
                        path = relative_path(bench.job(command['job'])/'inputs', handle)
                        if digest(path) == signature:
                            inputs[handle] = signature
                            break
            if len(inputs) != len(required):
                continue
        except (ToolFeedbackError, OSError, ValueError, KeyError, TypeError):
            continue
        key=digest(session/"workbench/jobs"/command["job"]/"REQUEST.json")[:20]
        folder=session.parent/"prelude_methods"
        folder.mkdir(exist_ok=True)
        row={"id":"case:"+key,"name":name,"version":item["version"],"method":item["method"],
             "summary":item["method"],"scope":"same_source","source":source,"based_on":refs,
             "applicability":item.get("applicability",item.get("recheck","")),"validated_inputs":inputs,
             "code":{n:bind(p) for n,p in scripts.items()},
             "paths":["case/"+key+"/"+n for n in scripts],"workbench_job":command,
             "input_handles":list(request["inputs"]),
             "input_sha256":{name:record["sha256"] for name,record in request["inputs"].items()},
             "argv":request["argv"],"timeout_s":request["timeout_s"],
             "declared_outputs":request.get("declared_outputs",[])}
        output=folder/(key+".json")
        dump(output,row)
        approved.append(bind(output))
    return approved
