"""Curated display of a sealed historical Prelude archive. Never changes owner records.

Lookup is by immutable case ID, so new cases sharing a tag or UID retain the current owner's wording.
The original agreements and the exact code or script references remain available on explicit read.
"""
# Verified old programs with additional material proxies. Never infer this from a query or asset word.
HISTORICAL_MATERIAL = {}
MATERIAL_NOTE='此历史实现依赖旧散料代理。当前保留容器、工作面和独立操作物，散料只记原片语义。'

def card_scope(card,row):
    projection=_CASES.get(card.get('id'))
    if not projection:return card
    mode,show,keep,_,_=projection
    title,action,focus,_,_=_MODES[mode]
    short=dict(card)
    if 't' not in show:short['title']=title
    if 'k' not in show:short['takeaway']=focus
    first=row['task']['fast_path'][0] if 0 in keep and row['task'].get('fast_path') else None
    short['first_action']=(first[:320] if first and len(first)<=320 else action)
    return short

def on_read(result,name,idx,route):
    projection=_CASES.get(name)
    if not projection:return result
    # Task and Guide carry the original tags. Scope applies only to historical
    # excerpts. Never override an actual guide written by a later owner.
    mode,show,keep,avoid,offer=projection
    title,action,focus,archive,builtin=_MODES[mode]
    task=result['record']['task']
    if 'guide' in result:
        guide=dict(result['guide'])
        guide['origin']='原角色记录摘录。当前用途由库整理，完整原件在 record.task。'
        if 't' not in show:guide['title']=title
        if 's' not in show:guide.pop('scenario',None)
        guide['fast_path']=[task['fast_path'][i] for i in keep if i<len(task['fast_path'])]
        guide['limits']=[task['avoid'][i] for i in avoid if i<len(task['avoid'])]
        guide['current_use']=action+' '+focus
        guide['historical_scope']=archive
        result['guide']=guide
    if (offer and name not in idx.gone and not any(m.get('tool')=='run_case_skill'
            for m in result.get('methods',()))):
        # This is an installed option for a different current scene. It is not an
        # execution by the historical owner or evidence about the new scene.
        from .library_index import record_allowed
        if not record_allowed(result['record']['origin']):return result
        n=idx.by_name.get('prelude:'+builtin)
        options=idx.render([n],route,max_count=1) if n is not None else []
        if options and options[0].get('kind')=='installed' and options[0].get('tool')=='run_case_skill':
            result['current_option']=options[0]
    return result


_MODES={
    'paper-track':('纸面支撑与工作边缘', '比较当前纸面边缘在接触、退出与放置时的实际位置。', '已有纸面运动通道时按具名关节和源时钟核对，区分估计与原始 GT。', '原例弯曲关节、下游回放与手控只对应原模型和原流程。', 'source-window-geometry'),
    'lead':('连接器放置与附属件承托', '核对放置角度与实际承托面。', '只有原片显示线缆承担支撑时才保留必要接触面。', '原例的承托拱形只属该连接器，附带引线无需柔性仿真。', 'source-support-access'),
    'cap':('瓶盖与配合面同钟核对', '取当前盖和容器的同钟世界位姿，核对配合面、轴线与口沿。', '原始可靠物体 GT 保留，估计和实测分开。', '原 Job、摘要、数值帧和导入脚本只对应原候选。 手部求解与后继派工属于原流程记录。', 'source-window-geometry'),
    'dispense':('涂抹工具与作业面', '核对工具支点、工作面高度、扫掠及释放空间。', '保留可操作表面和必要支撑。', '涂层、残留、铺展效果只作原片语义。', 'source-window-geometry'),
    'drawer':('抽屉与把手行程', '核对把手触达空间、抽屉相对行程及实际止挡。', '手部 GT 仅用于原片占位对照。', '原 Job、摘要、数值帧和导入脚本只对应原候选。 手部求解与后继派工属于原流程记录。', 'source-window-geometry'),
    'fixture':('操作面与机构配合', '核对当前工件的实际接触面、必要承托和动作净空。', '保留原片与手部 GT 的观察依据。', '原 Job、摘要、数值帧和导入脚本只对应原候选。 手部求解与后继派工属于原流程记录。', 'source-window-geometry'),
    'individual':('混合操作中的独立夹取对象', '保留实际逐个夹取或切分的物件，检查工作面和夹具行程。', '区分独立操作对象与未追踪的散料。', '不为散料增设逐粒成功条件。', 'source-window-geometry'),
    'paper':('纸面、纸叠或移动工件配准', '比较当前工件的同钟姿态、支撑高度和实际工作面。', '保留必要的工件运动和简化接触面。', '原 Job、摘要、数值帧和导入脚本只对应原候选。 手部求解与后继派工属于原流程记录。', 'source-window-geometry'),
    'pour':('开盖、倾倒与接收面', '在当前场景坐标系比较容器口和接收面的配准及净空。', '有盖时保留开合、旋转和放置机构。', '装料、逐粒运动和转移量只作原片语义。', 'source-window-geometry'),
    'rack':('容器倾倒与试管落座', '沿源时钟检查两容器口及试管进出路径。', '保留架孔、底托、口沿、夹具和真实回位净空。', '装料、逐粒运动和转移量只作原片语义。', 'source-window-geometry'),
    'scoop':('舀取与刮取工具', '用当前器具和容器核对取放支点、口沿通过与内部净空。', '保留工作面、器具初末承托和真实开口。', '装料、逐粒运动和转移量只作原片语义。', 'source-window-geometry'),
    'shelf':('容器搬运与台面承托', '从源位置核对器皿底部与承托面，再看搬运净空。', '保留支脚、台阶、止挡和真实口沿。', '装料、逐粒运动和转移量只作原片语义。', 'source-support-access'),
    'stir':('搅拌器具取放与承托', '核对器具落座、取放路径和容器内壁。', '保留真实承托、开口和杆端工作空间。', '装料、逐粒运动和转移量只作原片语义。', 'source-window-geometry'),
    'utensil':('餐具摆放与边缘承托', '核对餐具实际作业面、边缘接触及端点高度。', '保留影响落座的必要承托高度和路径。', '装料、逐粒运动和转移量只作原片语义。', 'source-support-access'),
    'write':('书写工具、笔帽与表面', '核对笔帽、放置承托和实际接触面。', '保留原片视角与可见作业面。', '笔迹、擦净效果和墨量只作原片语义。', 'source-window-geometry'),
}
_CASES = {}

# Site-owned seed data is provided only in the hash-bound deployment build.
