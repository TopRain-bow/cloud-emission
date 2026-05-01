path = r'd:\bigdata\carbon_system\Carbon_Project\Carbon_Cloud_System\backend\app\api\static\system.html'
with open(path,'r',encoding='utf-8') as f:
    lines = f.readlines()

new_menu = '''            <div class="my-4 border-t border-[var(--border-color)]"></div>
            <p class="px-3 text-xs font-bold uppercase tracking-wider mb-2 opacity-50">Home Management</p>
            <a onclick="loadContent('mgr-papers')" id="menu-mgr-papers" class="nav-item cursor-pointer flex items-center px-3 py-3 text-sm font-medium rounded-lg hover:bg-black/5 dark:hover:bg-white/5 transition">
                <i class="ph ph-article text-lg mr-3 text-purple-500"></i>论文管理
            </a>
            <a onclick="loadContent('mgr-images')" id="menu-mgr-images" class="nav-item cursor-pointer flex items-center px-3 py-3 text-sm font-medium rounded-lg hover:bg-black/5 dark:hover:bg-white/5 transition">
                <i class="ph ph-images text-lg mr-3 text-sky-500"></i>图片管理
            </a>
            <a onclick="loadContent('mgr-comments')" id="menu-mgr-comments" class="nav-item cursor-pointer flex items-center px-3 py-3 text-sm font-medium rounded-lg hover:bg-black/5 dark:hover:bg-white/5 transition">
                <i class="ph ph-chat-circle-dots text-lg mr-3 text-emerald-500"></i>评论管理
            </a>
'''

# 在第201行（个人中心 </a> 后，即第202行 </div> 之前）插入
# 第201行是 </a>（0-indexed=200），第202行是 </div>（0-indexed=201）
insert_at = 202  # 0-indexed，插在 </div> 前
lines.insert(insert_at, new_menu)

with open(path,'w',encoding='utf-8') as f:
    f.writelines(lines)
print('Done, inserted at line', insert_at)
