"""Shared role vocabulary. Contextual words aid lookup only; they never assert measurements."""
import re
import unicodedata
from functools import lru_cache
from .library_vocabulary import SPELLING, TYPES
from . import library_terms as vocabulary

RULES='role-and-physics-6'
DIMENSIONS={
 'hand-coordination':('coordination','handedness','hand-use-mode','hand-count','双手协调','手部协同','协同','用手方式'),
 'technique':('strategy','method','technique','control-strategy','动作策略','控制策略','技法','策略'),
 'failure':('failure-mode','physical-difficulty','symptom','physical-issue','症状','误差类型','失效模式','物理困难'),
 'wrist':('wrist-path','wrist-motion','wrist-correction','腕部处理','手腕处理'),
}
# Canonical phrases are shared by the writer, exact search, contextual lookup and method cards.
SAME={
 'hand-coordination':{
  'bilateral':'two-hand two-hands bimanual both-hands both-wrists bilateral-hand two-handed both-arms two-wrists left-and-right-hands 双手 两手 双手协作 双腕 两只手 左右手 两只腕 两个手腕 两边腕 双侧腕 两只手腕 左右腕',
  'unilateral':'single-hand one-hand one-handed single-handed 单手 单手操作',
  'handoff':'hand-over handoff-between-hands hand-to-hand hand-transfer 交接 双手交接 换手',
 },
 'operation-element':{
  'withdraw':'withdrawal withdraws withdrawing withdraw-hand hand-withdrawal retreat retract retracting retracted retraction retreating depart departure pull-back move-away pull-away draws-back coming-away back-away 撤离 回撤 撤手 撤出手 收手 回收手腕 撤回 收回 往回收 离开物体 收手时 退手 后撤 手移开 手拿开',
  'extract':'拔出 取出 拔掉 拔下 拔出来 取出来 抽出来 extraction pulls-out pull-out remove-from unplug unplugging extracting',
  'insert':'插入 插接 insertion insert-into plug-in 插进 插上 插进去 插回 plugging-in inserting plugged-in',
  'open':'打开 翻开 开启 opening',
  'close':'关闭 合上 闭合 关上 closing shut',
  'pull':'拉开 拉出 pull-open pulling',
  'push':'推入 推回 推进 push-in pushing',
  'press':'按压 按下 pressing',
  'staple':'装订 订纸 stapling',
  'lift':'抬起 抬升 提起 lifting',
  'stir':'搅拌 搅动 stirring',
  'scoop':'舀起 scooping',
  'shake':'摇动 振摇 shaking',
  'rotate':'转动 rotating rotation',
  'tighten':'拧紧 旋紧 screw-on screw-tighten tightening',
  'unscrew':'拧开 拧松 拧下 旋开 旋松 screw-off unscrewing',
  'release':'let-go releasing 减力释放 松手 放手',
  'twist':'twist twisting 旋拧 拧动',
  'regrasp':'换握 重抓 re-grip',
  'handoff':'hand-to-hand 交接 双手交接',
  'whole-palm-grasp':'whole-hand whole-hand-grip full-palm-grasp full-hand-grasp 掌抓 整手抓握',
  'finger-grasp':'fingertip-grasp finger-hold 手指抓握',
  'pinch':'pinch-grasp precision-pinch 精细捏持 捏取',
  'wipe':'擦拭 擦除 wiping',
  'pour':'倾倒 倒入 倒出 pouring',
 },
 'wrist':{
  'withdraw':'withdrawal hand-withdrawal retreat retract retraction departure 撤离 回撤 撤手 手腕回撤',
  'position-tracking':'wrist-tracking wrist-position-tracking 腕部跟踪 手腕位置跟踪',
  'roll':'wrist-roll 腕滚转 滚腕',
  'pronation':'pronate rotate-palm-down 前臂旋前',
  'supination':'supinate rotate-palm-up 前臂旋后',
 },
 'grasp':{'two-hand':'bilateral bimanual two-handed',
           'opposition':'thumb-opposition thumb-finger-opposition opposed-thumb 拇指对捏 拇指对指',
           'precision-pinch':'fine-pinch fingertip-pinch 二指捏 指尖捏持'},
 'failure':{
  'tracking-lag':'lag lagging latency-in-motion delayed delay delayed-retreat delayed-withdrawal lags behind-schedule withdrawal-lag retreat-lag wrist-lag wrist-tracking-lag position-lag tracking-delay motion-delay response-lag falls-behind fall-behind trailing-behind slow-to-follow too-late lags-behind 有些慢 慢了半拍 比预期晚 慢了一拍 慢半拍 慢一拍 拖后 跟不上 有点慢 跟得慢 跟得太慢 来不及 偏晚 太晚 晚了 滞后 延迟 跟踪滞后 撤离延迟 回撤滞后 手腕滞后',
  'tracking-ahead':'ahead early too-early premature-retreat premature-withdrawal tracking-lead 太早 偏早 抢先 早了 快了一拍 提前 过早 过早撤手 超前 跟踪超前',
  'slip':'sliding slippage contact-slip 滑移 打滑 打滑了 滑了 滑脱',
  'loss-of-support':'support-loss lost-support 失托 承托丢失',
  'penetration':'interpenetration clipping-through 穿透 穿入',
  'clearance':'clearance-loss insufficient-clearance 净空 净空不足',
  'oscillation':'wobble chatter jitter 振荡 颤动 抖动',
  'reset-only':'reset-only-replay reset-broadcast reset-only-fk 仅有初态',
 },
 'technique':{
  'windowed-command-lead':'windowed-control-lead tapered-control-lead bounded-command-lead tapered-command-lead windowed-command-advance command-lead 指令提前补偿 加窗超前补偿',
  'time-taper':'smooth-window smooth-taper 加窗 平滑过渡',
  'source-relative':'relative-to-source source-relative-edit 相对原轨迹 基于原轨迹',
 },
 'object-type':{'cylindrical-vessel':'圆柱容器 圆柱形容器 直筒容器','cup':'普通杯 无柄杯 水杯 杯子','mug':'有柄杯 马克杯 带柄杯','screw-cap':'旋拧盖 螺纹盖 screw-lid',
  'thin-sheet':'flat-sheet 薄片类','slender':'slim 细长形 长条','rod':'stick-like 棒 棍状','large-lid':'大盖 大盖子 large-cover',
  'small-flat':'small-flat-plate 小平板','large-cylinder':'large-cylindrical 粗圆柱形','cap':'普通盖'},
 'object-name':{'box':'箱子','pear':'梨子','pen':'墨水笔 钢笔','whiteboard-eraser':'board-eraser eraser dry-erase-eraser 白板擦 板擦','whiteboard':'white-board 白板',
  'paper':'sheet-of-paper paper-sheet sheets-of-paper 纸片 纸页 单页 纸 纸张','stapler':'stapling-machine 订书器 订书机','test-tube':'试管 玻璃试管','beaker':'玻璃烧杯',
  'usb-stick':'usb闪存盘 usb-闪存盘 u盘 u-盘 优盘 usb-thumb-drive usb-flash-drive','chopsticks':'筷子 筷','toothbrush':'牙刷'},
}
DIMENSIONS.update(vocabulary.FACETS)
SAME.update({'work-kind':vocabulary.WORK,'subject':vocabulary.SUBJECT})
for _a,_v in vocabulary.ACTS.items():
    SAME['operation-element'][_a]=' '.join(dict.fromkeys((SAME['operation-element'].get(_a,'')+' '+_v).split()))

def extend(spelling,canon):
    for k,values in SAME.items():
        table=spelling.setdefault(k,{})
        for v,aliases in values.items():
            for a in [v,*aliases.split()]:
                a=canon(a)
                if a in table and table[a]!=v:
                    raise ValueError('Conflicting Library spelling '+k+' '+a+' '+table[a]+' '+v)
                table[a]=v

def typed(k,v):
    if k=='operation-element' and v in ('双手回撤','双手撤离','双手撤手','两手撤离','双腕回撤'):
        return k,'withdraw'
    if k in ('grasp','hand-role','hand-use') and v in ('bimanual','bilateral','two-hand','two-hands','two-handed','both-hands','双手','双手协作','单手','unilateral','one-handed','single-hand'):
        return 'hand-coordination',v
    if k=='wrist':
        if v=='tracking':return k,'position-tracking'
        if v in ('retreat-lag','withdrawal-lag','wrist-lag','wrist-tracking-lag'):return 'failure','tracking-lag'
        if v in ('bilateral-position-tracking','bimanual-position-tracking'):return k,'position-tracking'
        if v in ('windowed-command-lead','tapered-control-lead','tapered-command-lead'):return 'technique',v
    return k,v

# Strictly bounded extraction from positive labels or role titles. Never infer load,
# hand selection or wrist posture from object inventory, failures or stage outcome.
def _literal(s):
    v=re.escape(s).replace(r'\-',r'[\s_\-]+')
    a=r'(?<![a-z0-9])' if s[0].isascii() else ''
    b=r'(?![a-z0-9])' if s[-1].isascii() else ''
    return a+v+b

def kfast(facet,alias):
    return facet=='failure' and alias in ('delayed-retreat','delayed-withdrawal','withdrawal-lag','retreat-lag','撤离延迟','回撤滞后','过早撤手','premature-retreat','premature-withdrawal')
@lru_cache(maxsize=2)
def _tokens(title=False):
    table={}
    for facet in ('operation-element','hand-coordination','failure','object-name','object-type','grasp','wrist','technique','subject','work-kind'):
        if title and facet not in ('operation-element','failure','wrist','hand-coordination'):continue
        for a,v in SPELLING[facet].items():
            if not a or (len(a)<2 and a not in ('抓','拿','手','捏','放','按','拧','推','拉','舀','擦','算','测')) or (a.isascii()and len(a)<3 and a not in ('ik','fk')):continue
            if kfast(facet,a):continue
            if title and facet=='operation-element' and v!='withdraw':continue
            if title and facet=='failure' and v not in ('tracking-ahead','tracking-lag'):continue
            if facet=='operation-element' and a in ('cap','hold','grip','heat','write','remove','place','掌握'):continue
            if facet=='object-type'and v in ('object','vessel','container','pad','tool','support','base'):continue
            table.setdefault(a,(facet,v))
    if not title:
        table['手']=('subject','hand')
        table['usb']=('object-type','usb')
        # A qualifier such as index-finger is stronger than its individual words.
        for a in ('open-fingers','open-the-fingers','finger-extension','finger-opening','张开手指','手指张开'):table[a]=('operation-element','extend-fingers')
        for a in ('close-fingers','close-the-fingers','finger-flexion','finger-closing','手指闭合','合拢手指'):table[a]=('operation-element','flex-fingers')
        table['净空']=table['clearance']=('subject','clearance')
        table['滑移速度']=('subject','slip')
        table['受力分析']=('subject','contact-load')
        table['接触载荷']=('subject','contact-load')
        table['相对位姿偏差']=('subject','relative-pose')
        for a in ('finger-opposition','opposed-fingertip-contacts','opposed-fingertips','finger-pad-opposition','对指接触'):
            table[a]=('grasp','opposition')
        table['指尖捏']=('operation-element','pinch')
        for name in ('纸边','纸张边缘','纸面','纸的边缘','薄纸','a4纸','paper-edge'):table[name]=('object-name','paper')
        table['thumb-oscillation']=('subject','thumb')
        table['hand-off']=('operation-element','handoff')
        table['usb-port']=('object-type','socket')
        table.update({'箱子':('object-name','box'),'三指抓握':('grasp','tripod-pinch'),'三点捏合':('grasp','tripod-pinch'),'三指捏持':('grasp','tripod-pinch'),'三指对捏':('grasp','tripod-pinch'),'三指握笔':('grasp','tripod-pinch'),'三指执笔':('grasp','tripod-pinch'),'掌托':('grasp','support-from-below'),'托起来':('operation-element','lift'),'从下方托':('grasp','support-from-below')})
    for a in ('trail','trails','trailing','lags','delays','lagged'):
        table[a]=('failure','tracking-lag')
    return re.compile('|'.join(_literal(a)for a in sorted(table,key=lambda t:-len(t)))),table

def _single_label(raw):
    # An explicit facet or an isolated canonical verb isn't ambiguous prose.
    # Do not change substring extraction in 'hold out', 'in place', etc.
    if len(raw)>90:return ()
    field,sep,value=raw.strip().partition(':')
    if not sep:field,value='',field
    key=re.sub(r'[\s_-]+','-',value.strip())
    if not field and key=='pick':return (('operation-element','lift'),)
    domains=('operation-element','work-kind','hand-coordination','subject','grasp','wrist','object-name','object-type','failure','technique')
    if field and field not in domains:return ()
    options={(k,SPELLING[k][key])for k in domains if (not field or k==field) and key in SPELLING.get(k,{})}
    if len(options)==1:return tuple(options)
    return ()

def _digit_words(text):
    # An index into an array, a retaining ring and a middle layer are not digits.
    # Only expand anatomical abbreviations in locally supported contexts.
    if not re.search(r'\b(?:left|right|small)[\s_-]',text):return text
    text=re.sub(r'\bsmall[\s_-]+fingers?\b','little finger',text)
    def expand(m):
        start,end=m.span()
        near=text[max(0,start-85):end+100]
        after=text[end:end+58]
        if re.search(r'\b(?:retaining|seal|metal|locking|wedding|mounting|jewell?ery|keyring|gasket|array|bisect|insertion point|database|table lookup|binary search)\b',near):return m[0]
        anatomy=re.search(r'\b(?:thumbs?|pinky|pinkie|finger\w*|digits?|pip|dip|mcp)\b',near)
        if m[1]=='index':
            explicit=re.match(r'[\s_-]+(?:clearance|gaps?|contacts?|normal|loads?|forces?|pressure|collision|flexion|extension|curls?|joint|tip|pad|distal|knuckle|proximal|slipping|slips?)\b',after)
            motion=re.match(r'[\s_-]+(?:via|during|while|firmly|enters?|entered)\b',after)
            if not (explicit or motion and (anatomy or re.search(r'\b(?:wrist|hand)\b',near))):return m[0]
        elif not (anatomy and re.match(r'(?:[\s_-]+(?:contacts?|gap|load|drives?|flexion|extension|arcs?|pads?|tip|knuckle|and|from|only|edge)\b|[,/])',after)):
            return m[0]
        return m[0]+' finger'
    return re.sub(r'\b(?:left|right)[\s_-]+(?:hand[\s_-]+)?(index|middle|ring)(?![a-z0-9])',expand,text)

def method_concepts(text):
    # A search *for a pose*, or retrieving an object, does not index a Library.
    return [(k,v) for k,v in concepts(text) if (k,v)!=('work-kind','index')]

def concepts(text,*,title=False,negative=False):
    raw=unicodedata.normalize('NFKC',str(text)).casefold()[:1300]
    if not title and not negative and ':' in raw:
        label=_single_label(raw)
        if label:return label
    raw=_digit_words(raw)
    # A unilateral constraint is a mechanics condition. Do not infer a hand count.
    raw=re.sub(r'\bunilateral(?=[\s_-]+(?:contacts?|normal|constraint|clearance|distance|limits?|friction|collision|joint|force|support|boundar\w*)\b)','',raw)
    raw=re.sub(r'\b(?:one|a)[\s_-]+hand\b(?=[^.;!?]{0,160}\b(?:(?:the\s+)?other[\s_-]+hand\b|another[\s_-]+hand\b|while\s+(?:the\s+other|another)\b))','bilateral',raw)
    raw=re.sub(r'一只手(?=[^。！？；]{0,60}另(?:一只)?手)','双手',raw)
    if not title:
        raw=re.sub(r'\b(?:both|two)\s+(?:hands|wrists)\s+(?:are\s+)?late\b', r'bilateral tracking-lag',raw)
        raw=re.sub(r'\b(?:lagg(?:s|ing)?|laggin|lagging)\b','lag',raw)
        raw=re.sub(r'\b(?:withdrwal|withdrawl|retr[a-z]?at)\b','withdrawal',raw)
        raw=re.sub('双手腕','双腕',raw)
        raw=re.sub('(?<!烧)(?:扶住|扶稳|扶持|扶)(?=杯(?:子|壁|身|底|口)?)(?!杯盖)','扶稳 ',raw)
        raw=re.sub(r'(?<!烧)(?<!克)(?<!量)(?<!酒)杯(?=[壁身底口里]|$|[\s,，。])','杯子 ',raw)
        raw=re.sub(r'(?<![英凤雪])梨(?!子|花|树)','梨子',raw)
        raw=re.sub(r'(?<![分])切(?=梨|苹果|面包)',' cut ',raw)
        raw=re.sub(r'(?:相对(?:于)?)(?=[\w ]{1,12}(?:的|坐标系)\s*(?:gt\s*)?(?:角度|位置|旋转|姿态|位姿|偏差|位移|转角))','相对位姿 ',raw)
        raw=re.sub(r'(?<![a-z])u\s*盘','u盘',raw)
        raw=re.sub(r'(?:相对(?:于)?)(?=[\w ]{1,12}(?:的|坐标系)\s*(?:gt\s*)?(?:角度|位置|旋转|姿态|位姿|偏差|位移|转角))','相对位姿 ',raw)
        raw=re.sub(r'(?<![a-z])usb\s*(?:插口|接口|端口|口|插座|port\b)','usb-port',raw)
        raw=re.sub(r'(?:usb|u盘|优盘)\s*(?:怎么|该|要)?拔(?!出|下|掉)','usb-stick 拔出',raw)
        raw=re.sub(r'(?<![a-z])(usb|u盘|优盘)\s*插(?!口|座|板|入|接|进|上|回)',r'\1 插入',raw)
        raw=re.sub(r'\b(?:both|two)\s+hands?\s+(?:are\s+)?(?:getting|moving)\s+away','bilateral withdraw',raw)
        raw=re.sub(r'\b(?:both|two)\s+wrist[s]?\b','bilateral wrists',raw)
        raw=re.sub(r'(?<![a-z])(?:退|撤)得(很|太|有点)?慢','回撤滞后',raw)
        raw=re.sub(r'\bhand[- ]?off\b','handoff',raw)
        raw=re.sub(r'(原手|手部|手|物体|对象)\s*(?:g\s*t|真值)',lambda m:('手部gt' if '手'in m[1] else '物体gt'),raw)
        raw=re.sub(r'(?:有没(?:有)?|有无|是否(?:存在|有)?)\s*(?=穿入|穿透|干涉|碰撞|相交|打滑|滑移|接触|抓握|承托)','',raw)
        raw=re.sub(r'\b(?:translation|rotation|angular|position|orientation|pose)(?:\s+(?:error|wrt|relative))?\s+(?:in|relative\s+to)\s+(?:the\s+)?[\w-]+\s+(?:local\s+)?frame\b','relative-pose',raw)
        raw=re.sub(r'(?<![a-z])相对\s*(?:(?:[a-z]+|瓶身|底座|物体|对件|工件|把手|容器)(?:的)?)\s*(?=位置|位移|姿态|转角|旋转|角度|偏差)','相对',raw)
        # Scope a rejected inspection to its object. "无需检查承托，检查相交"
        # still asks for an inspection. A question about existence is positive.
        raw=re.sub(r'(?:不必|不用|不需要|无需|不要|别|忽略|避免|排除|跳过)(?:再|去|检查|查|看|做|测|量|计算|判断|复核|比较|分析|考虑|检测|复测){1,3}\s*(?=穿入|穿透|干涉|净空|碰撞|相交|打滑|滑移|接触|抓握|承托|支撑|插值|帧间)','无需',raw)
        raw=re.sub(r'\b(?:not|skip|avoid|without|ignore|exclude|never)\s+(?:(?:check|inspect|measur|test|calculat|comput)\w*\s+)?(?:for\s+)?(?:(?:the|a|any)\s+)?(?=(?:interpolat\w*|penetrations?|clearance|contacts?|support|collisions?|intersections?|slip\w*)\b)','not ',raw)
        # Registration of a tracking frame is distinct from converting file formats
        # or generic projection. Preserve explicit writing instruments and negation.
        raw=re.sub(r'(?<![a-z])(?:mocap|fiducial|tracker|marker)s?(?:[\s_-]+(?:frame|coordinate|system|origin)s?){0,2}[\s_-]+transform(?:ation)?s?\b',
                   lambda m:m[0] if re.search(r'white[\s_-]*board[\s_-]+$',m.string[max(0,m.start()-20):m.start()]) else 'registration',raw)
    if not raw:return ()
    rx,table=_tokens(title);out=[]
    for m in rx.finditer(raw):
        val=re.sub(r'[\s_-]+','-',m.group(0))
        k,v=table[val]
        left=raw[max(0,m.start()-19):m.start()]
        excluded=bool(re.search(r'(?:\b(?:no|not|without|never|unlike|avoid)\s+(?:any\s+)?|没有|并非|避免|不是|无|不要|未发现|别|防止|无需|不需要|排除|不做)\s*$',left))
        right=raw[m.end():m.end()+45]
        vicinity=raw[max(0,m.start()-44):m.start()]+' '+right
        # A source narrative may distinguish intended effects from recorded evidence.
        # This neither asks for measurements nor prohibits measuring the actual response.
        if not title and (k,v)==('work-kind','measure'):
            if val=='measured' and re.search(r'\b(?:intended|requested)(?:\s+(?:effects?|outcomes?|results?))?\s*,\s*not\s+$',raw[max(0,m.start()-50):m.start()]) and re.match(r'(?:\s+(?:results?|effects?|outcomes?))?\s*(?:[.;!?]|$)',right):continue
            if val in ('实测','测量') and re.search(r'(?:预期|期望|意图|目标)(?:的)?(?:效果|结果)?[,、]\s*(?:暂|尚)?未(?:经|作)?\s*$',left) and re.match(r'\s*(?:[。.!?;]|$)',right):continue
        if val=='cup' and k in ('object-name','object-type'):
            # Cupping a workpiece with the hand is not evidence of a drinking vessel.
            if (re.match(r'[\s_-]+(?:low\b|and[\s_-]+brace[\s_-]+intervals?\b|(?:the|a|an|this|that|its)[\s_-]+[a-z])',right)
                or re.search(r'\b(?:low|palm|finger|fingers|thumb|hands?)[\s_-]+$',left)):
                continue
        if k=='object-name' and val in ('tripod','scale','marker','box','bowl'):
            # Distinguish grasp, geometry, coordinate and dimensional terms
            # from named assets. Literal IDs and explicit tag filters are untouched.
            if val=='tripod' and (
                re.match(r'[\s_-]+(?:grip|grasp|opposition|pinch|exchange|transition|contact|regrasp|and[\s_-]+margin[\s_-]+brace)s?\b',right)
                or re.search(r'\b(?:barrel|distal|shaft|writing|fingers?|fingerpad|pencil|pen)[\s_-]+$',left)):
                k,v='grasp','tripod-pinch'
            elif val=='scale' and (re.search(r'\b(?:micron|milli(?:met(?:er|re))?|mm|cm|small|large|unit|time|world|length|pixel|local|distance)[\s_-]+$',left)
                                   or re.match(r'[\s_-]+(?:factor|parameter|units?|correction|ratio|drift|mismatch)\b',right)):continue
            elif val=='marker' and re.match(r'[\s_-]+(?:frame|transform|coordinate|origin|mocap)s?\b',right) and 'whiteboard' not in left:k,v='subject','pose'
            elif val=='box' and (re.search(r'\b(?:sheet|convex|shell|zero|bounding|aabb|oriented(?:[\s_-]+(?:local|palm))?)[\s_-]+$',left)
               or re.match(r'[\s_-]+(?:constrain(?:ts?|ed)|versus[\s_-]+convex|corners?|overlap|separation|bounds?|mesh|zero|\d+)\b',right) and not re.search(r'\b(?:the|a|this|that|open|close|move|cardboard|wooden)[\s_-]+$',left)):
                k,v='subject','geometry'
            elif val=='bowl' and (re.search(r'\b(?:spoon|ladle|working)[\s_-]+$',left)
                     or re.match(r'[\s_-]+of[\s_-]+(?:(?:the|a)[\s_-]+)?(?:spoon|ladle)\b',right)):
                if 'spoon' in vicinity:k,v='object-name','spoon'
                else:continue
        if val=='按' and re.match(r'(照|原|照着|需|帧|照|现|位置|同|时间|顺序|物体|数量|类型|组|类别|(?:[^，。；\s]{0,8})(?:系|坐标|真值|轨迹|参考|时钟|时窗|顺序|[gG][tT]))',right):continue
        if val=='index' and (k,v)==('work-kind','index'):
            # Avoid reading anatomical names as filing operations, or timeline offsets as either.
            if re.search(r'(?:frame|time|row|sample|column|array|table|object|joint|body|geom|file|motion)[\s_-]+$',left):continue
            if not re.search(r'(?:lookup|build|inverted|search|library|tag|database|catalog|keyword|file|log|history|vector)[\s_-]+$',left) and re.search(
                r'(?<![a-z0-9])(?:thumb|forefinger|strike|fingers?|fingertips?|grasp|grip|regrasp|middle|pinky|pinkie|ring|pad|distal|proximal|oppos\w*|mcp|pip|dip|pinch|knuckle|phalan\w*|loaded)(?![a-z0-9])',vicinity):
                k,v='subject','index-finger'
            elif not re.search(r'(?:lookup|build|inverted|search|library|tags?|database|catalog|keyword|file|history|vector|records?)',vicinity):continue
        if val in ('roll','滚转') and k=='wrist' and not re.search(r'(?<![a-z])wrist|腕',vicinity):continue
        if val=='load' and (re.search(r'(?:loose|bulk|free|carried|payload|floating|granular)[\s_-]+$',left)
                            or re.match(r'[\s_-]+(?:(?:the|a)\s+)?(?:data|files?|mesh|model|inputs?|record|artifacts?|json|npz|trajectory|replay|code|xml|configuration|archive|reference|state|from|xyz)\b',right)):continue
        if val=='close' and re.match(r'[\s_-]+(?:to|enough|by|proximity|range|contact)\b',right):continue
        if val in ('open','opening','close','closing') and re.match(r'[\s_-]+(?:(?:the|a|both|left|right|free)\s+)*(?:hand|finger|palm|thumb|file|folder|library|report|source|gap|view|interval|handed|mesh|channel)s?\b',right):continue
        if excluded!=negative:continue
        if k=='failure' and v=='tracking-ahead' and re.match(r'\s*(?:补偿|修正|指令|控制|调整|驱动)',raw[m.end():]):continue
        if k=='failure' and v=='tracking-lag'and m[0]=='有点慢'and not any(w in raw for w in ('手','动作','轨迹','跟踪','回撤','腕')):continue
        if k=='failure'and v=='tracking-lag'and re.search(r'(?:\b(?:api|transport|network|sensor|response|render)|网络|传输|渲染|执行时间|接口|调用)\s*$',left):continue
        if k=='failure' and v=='tracking-ahead' and (re.match(r'\s*(?:compensation|command|edit|control|correction)\b',raw[m.end():]) or re.search(r'command\s*$',left)):continue
        if k=='operation-element'and v=='open' and re.match(r'[- ](?:vessel|end|source|loop|top)\b',raw[m.end():]):continue
        if (k,v) not in out:out.append((k,v))
        if not title and val.endswith('瓶盖') and ('object-name','bottle-cap') not in out:out.append(('object-name','bottle-cap'))
        if val in ('opposed-fingertip-contacts','opposed-fingertips','finger-pad-opposition','对指接触'):
            out.append(('subject','finger'))
        if val in ('三指握笔','三指执笔') and ('operation-element','write') not in out:out.append(('operation-element','write'))
        if val=='thumb-oscillation':out.append(('failure','oscillation'))
        if val=='受力分析':out.append(('work-kind','analyze'))
    if ('object-type','usb')in out and any(a in out for a in (('operation-element','insert'),('operation-element','extract'))):
        out.remove(('object-type','usb'))
        if ('object-name','usb-stick')not in out:out.append(('object-name','usb-stick'))
    if title:
        wrist=any(s in raw for s in ('wrist','腕'))
        if wrist and ('operation-element','withdraw')in out:out.append(('wrist','withdraw'))
        # Never infer a specific finger strategy from a title alone.
        out=[(k,v)for k,v in out if k in ('hand-coordination','wrist','operation-element','failure')]
        if ('failure','tracking-lag')in out and not wrist and ('operation-element','withdraw')not in out:
            out.remove(('failure','tracking-lag'))
    if not out and not negative and not title:return _single_label(raw)
    return tuple(out)


# Search projections are never written back as asset identities, job bindings or proof.
ASSEMBLIES={
 'stapler':('stapler-base','stapler-lever'),
 'microwave':('microwave-door','microwave-cavity','microwave-lever'),
 'laptop':('laptop-lid','laptop-base'),
 'desk-lamp':('desk-lamp-base','desk-lamp-head'),
 'pencil-sharpener':('pencil-sharpener-base','pencil-sharpener-handle')}
DISTINCT={
 'hand-coordination':(('bilateral','unilateral'),),
 'operation-element':(('insert','extract'),('tighten','unscrew'),('open','close'),
      ('cap','uncap'),('push','pull'),('ignite','extinguish')),
 'failure':(('tracking-ahead','tracking-lag'),),
 'wrist':(('pronation','supination'),('flexion','extension'),('ulnar-deviation','radial-deviation'))}
OPPOSITE={(k,v):(k,w) for k,groups in DISTINCT.items()for a,b in groups for v,w in ((a,b),(b,a))}

def lookup_name(raw):
    """Normalize lookup syntax only. Do not rewrite method identity or a filesystem path."""
    if not isinstance(raw,str):return raw
    cleaned=unicodedata.normalize('NFKC',raw).strip()
    m=re.fullmatch(r'(task[-_](?:find|tags?|case|guide|code))\s*(?:[:/]\s*(.*))?',cleaned,re.I|re.S)
    if not m:return raw
    kind=m[1].casefold().replace('_','-');body=(m[2]or'').strip()
    if kind in ('task-case','task-code','task-guide'):
        if re.fullmatch('[a-f0-9]{24}',body):return kind+':'+body
        return raw
    if kind=='task-tags':return kind+(':'+body if body else '')
    if kind=='task-tag':
        # Exact filters remain strict AND. Natural phrases can also arrive at
        # the legacy tag entry. Keep a literal slash in values such as n/a.
        parts=re.split(r'\s*(?:\||[，,;&；+、]|\s+and\s+)\s*',body,flags=re.I)
        pairs=[re.split(r'\s*[:=/]\s*',p,maxsplit=1)for p in parts if p]
        if pairs and all(len(p)==2 and all(p)for p in pairs):
            return kind+':'+'|'.join(':'.join(p)for p in pairs)
        if not any(x in body for x in (':','=','/')) and body:
            return 'task-find:'+body
    return kind+':'+body

# Method titles are searchable clues. These words have no effect on task identity,
# automatic offers, qualifier status, object mapping or control selection.
_TITLE_EQUIV={
 'shaft':'rod shaft 细杆 细棒 细长杆 细长棒 玻璃棒 杆身 棒身',
 'flank':'flanks flank 侧面 侧翼 侧缘',
 'asymmetric':'asymmetry asymmetrical asymmetric 不对称 非对称',
 'timing':'timing time 时序 时机',
 'sweep':'swept sweeping sweep 扫过 扫掠',
 'overlap':'overlap overlapping 重叠 交叠',
 'support':'support supported supporting 承托 支撑',
 'pivot':'pivot pivoting 枢转 支点 转心',
 'return':'return returning 放回 回程',
 'wrist':'wrists wrist 手腕 腕部',
 'digit':'digit finger 单指 手指',
 'withdraw':'retract withdraw withdrawal retraction 撤离 回撤 撤手',
}
_TITLE_WORD={v:k for k,vs in _TITLE_EQUIV.items()for v in vs.split()}
_TITLE_RX=re.compile(r'[a-z]{3,}|'+ '|'.join(sorted((v for v in _TITLE_WORD if not v.isascii()),key=len,reverse=True)))
_TITLE_STOP=frozenset('and the with without for from into how what over find search method methods guide library tool check measure compute please can this that use using'.split())
def title_words(text):
    return {_TITLE_WORD.get(v,v)for v in _TITLE_RX.findall(text)if v not in _TITLE_STOP}

