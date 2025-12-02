import os
import sys
import numpy as np
import pandas as pd
import umap
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from dash import Dash, dcc, html, Input, Output, no_update, callback_context

# ==========================================
# 1. 全局配置 & 服务器适配
# ==========================================

# 【服务器适配】获取当前脚本所在目录，构建相对路径
# 这样无论在你的电脑还是在云服务器，都能找到 headphone_data 文件夹
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "headphone_data")

N_NEIGHBORS = 25
MIN_DIST = 0.1
N_CLUSTERS = 8

TARGET_LANDMARKS = [
    "Sennheiser HD 600", "Sennheiser HD 800 S",
    "Beyerdynamic DT 770 Pro", "Beyerdynamic DT 1990",
    "AKG K701", "HiFiMAN Sundara", "HiFiMAN Arya",
    "Sony WH-1000XM4", "Sony MDR-7506", "Meze 99 Classics",
    "Focal Utopia", "Audio-Technica ATH-R70x"
]

# ==========================================
# 2. 初始化 App (关键步骤)
# ==========================================

app = Dash(__name__)
app.title = "Headphone Analytics"

# 【服务器适配】暴露 server 变量给 Gunicorn 使用
server = app.server


# ==========================================
# 3. 数据加载与处理
# ==========================================

def load_data_fast(root_dir):
    data_matrix = []
    names_list = []
    frequency_axis = None

    print(f"Server Log: Scanning data directory: {root_dir} ...")

    # 检查路径是否存在
    if not os.path.exists(root_dir):
        print(f"CRITICAL ERROR: Data directory not found at {root_dir}")
        return np.array([]), [], None

    csv_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith('.csv'):
                csv_files.append(os.path.join(dirpath, f))

    if not csv_files:
        print("CRITICAL ERROR: No CSV files found!")
        return np.array([]), [], None

    # 读取第一个文件建立基准
    try:
        first_df = pd.read_csv(csv_files[0])
        frequency_axis = first_df['frequency'].values
        idx_1khz = (np.abs(frequency_axis - 1000)).argmin()
        n_freq = len(frequency_axis)
        print(f"Server Log: Frequency axis locked. {n_freq} points.")
    except Exception as e:
        print(f"Error reading first file: {e}")
        return np.array([]), [], None

    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            if len(df) != n_freq: continue
            raw_curve = df['raw'].values
            normalized_curve = raw_curve - raw_curve[idx_1khz]
            name = os.path.basename(file_path).replace('.csv', '')
            data_matrix.append(normalized_curve)
            names_list.append(name)
        except:
            continue

    return np.array(data_matrix), names_list, frequency_axis


# 执行加载
try:
    X_raw, names, freq_axis = load_data_fast(DATA_ROOT)
    if len(names) == 0:
        print("System Exit: No valid data loaded.")
        # 在本地开发可以 exit，但在服务器最好不要直接 crash，不过这里没数据无法运行
        sys.exit(1)
    print(f"Server Log: Loaded {len(names)} samples.")
except Exception as e:
    print(f"System Error: {e}")
    sys.exit(1)

# ==========================================
# 4. 核心算法
# ==========================================

print("Server Log: Standardizing data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

print("Server Log: Running UMAP...")
reducer = umap.UMAP(
    n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, n_components=2, metric='correlation', random_state=42
)
embedding = reducer.fit_transform(X_scaled)

print(f"Server Log: Running KMeans (K={N_CLUSTERS})...")
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)
cluster_labels = kmeans.fit_predict(embedding)

# ==========================================
# 5. 智能标注逻辑
# ==========================================

mask_subbass = (freq_axis >= 20) & (freq_axis <= 60)
mask_bass = (freq_axis >= 60) & (freq_axis <= 250)
mask_treble = (freq_axis >= 4000) & (freq_axis <= 10000)

cluster_names_map = {}
for i in range(N_CLUSTERS):
    mask = (cluster_labels == i)
    if not np.any(mask): continue  # 防止空簇报错

    avg_curve = X_raw[mask].mean(axis=0)
    s_sub = np.mean(avg_curve[mask_subbass])
    s_bass = np.mean(avg_curve[mask_bass])
    s_treble = np.mean(avg_curve[mask_treble])

    label = f"Group {i}"
    if s_sub < -2.0:
        if s_treble > 2.0:
            label = "Analytical / Open-Back (Bright)"
        elif abs(s_bass) < 2.0:
            label = "Neutral / Open-Back (Reference)"
        else:
            label = "Bass-Light"
    elif s_sub > 5.5:
        if s_treble > 3.0:
            label = "V-Shape (Basshead)"
        else:
            label = "Dark / Warm Bass"
    else:
        if s_sub > 1.5 and abs(s_treble) < 3.0:
            if s_bass > 3.5:
                label = "Warm / Harman (Closed)"
            else:
                label = "Harman Target Compliant"
        elif s_treble > 3.5:
            label = "Bright / Treble-Forward"
        else:
            label = "Balanced / Smooth"
    cluster_names_map[i] = label

final_labels = [cluster_names_map[l] for l in cluster_labels]

df_plot = pd.DataFrame(embedding, columns=['x', 'y'])
df_plot['Name'] = names
df_plot['Label'] = final_labels
df_plot['id'] = df_plot.index

# ==========================================
# 6. 预生成主图 (2D + 地标)
# ==========================================
print("Server Log: Generating Main Figure...")

fig_main = px.scatter(
    df_plot, x='x', y='y', color='Label',
    hover_name='Name',
    custom_data=['id'],
    title=f"Headphone Sound Signature Map ({len(names)} models)",
    height=850,
    opacity=0.6,
    color_discrete_sequence=px.colors.qualitative.Bold
)
fig_main.update_traces(marker=dict(size=8, line=dict(width=0.5, color='DarkSlateGrey')))

# 设置 uirevision 保持视图状态
fig_main.update_layout(
    plot_bgcolor='white',
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.8)"),
    clickmode='event+select',
    uirevision='constant_dataset'
)
fig_main.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
fig_main.update_yaxes(showgrid=True, gridcolor='#f0f0f0')

# 添加静态文本标注
for target in TARGET_LANDMARKS:
    matches = df_plot[df_plot['Name'].str.contains(target, case=False, regex=False)]
    if not matches.empty:
        row = matches.iloc[0]
        fig_main.add_annotation(
            x=row['x'], y=row['y'], text=row['Name'],
            showarrow=True, arrowhead=1, arrowcolor="#555",
            ax=0, ay=-25, font=dict(size=10, color="black"),
            bgcolor="rgba(255,255,255,0.85)", bordercolor="#ccc", borderwidth=1, opacity=0.9
        )

# ==========================================
# 7. 构建布局 (Layout)
# ==========================================

# 搜索选项列表
search_options = [{'label': name, 'value': i} for i, name in enumerate(names)]

SIDE_PANEL_STYLE = {
    "position": "fixed", "top": 0, "right": 0, "bottom": 0, "width": "35%",
    "padding": "20px", "background-color": "#f9f9f9",
    "box-shadow": "-4px 0px 15px rgba(0,0,0,0.1)", "overflow-y": "auto", "z-index": 1000
}
MAIN_PANEL_STYLE = {"width": "65%", "padding": "10px"}

app.layout = html.Div([
    html.Div([
        dcc.Graph(
            id='umap-graph',
            figure=fig_main,
            config={'scrollZoom': True, 'displayModeBar': True}
        )
    ], style=MAIN_PANEL_STYLE),

    html.Div([
        # 搜索框
        html.Label("🔍 Search Headphone:", style={'font-weight': 'bold'}),
        dcc.Dropdown(
            id='search-dropdown',
            options=search_options,
            placeholder="Type to search (e.g. HD600)...",
            searchable=True,
            clearable=True,
            style={'margin-bottom': '20px'}
        ),

        html.H2("Frequency Response", style={'margin-bottom': '10px'}),
        html.Div(id='headphone-name',
                 style={'font-size': '18px', 'font-weight': 'bold', 'color': '#333', 'margin-bottom': '5px'}),
        html.Div(id='cluster-badge', style={'margin-bottom': '20px'}),

        dcc.Loading(
            id="loading-1", type="circle",
            children=dcc.Graph(id='freq-response-graph', config={'displayModeBar': False})
        ),

        html.Hr(),
        html.Div([
            html.H4("How to use:"),
            html.Ul([
                html.Li("Type in the SEARCH box to find a specific model."),
                html.Li("Hover over map points to preview curves."),
                html.Li("Landmarks are pre-labeled for orientation.")
            ])
        ], style={'color': '#666', 'font-size': '14px'})

    ], style=SIDE_PANEL_STYLE)
])


# ==========================================
# 8. 回调函数 (Callbacks)
# ==========================================

# 回调 1: 处理搜索高亮
@app.callback(
    Output('umap-graph', 'figure'),
    Input('search-dropdown', 'value')
)
def highlight_search_result(selected_index):
    # 使用 Patch 机制或者新建 Figure 对象
    patched_fig = go.Figure(fig_main)

    if selected_index is not None:
        row = df_plot.iloc[selected_index]
        # 红色高亮圈
        patched_fig.add_trace(go.Scatter(
            x=[row['x']], y=[row['y']],
            mode='markers',
            marker=dict(
                size=20, color='rgba(0,0,0,0)',
                line=dict(color='red', width=3), symbol='circle-open'
            ),
            name='Search Result', showlegend=False, hoverinfo='skip'
        ))
        # 红色中心点
        patched_fig.add_trace(go.Scatter(
            x=[row['x']], y=[row['y']],
            mode='markers', marker=dict(size=5, color='red'),
            showlegend=False, hoverinfo='skip'
        ))

    return patched_fig


# 回调 2: 更新右侧面板 (搜索 vs 悬停)
@app.callback(
    [Output('freq-response-graph', 'figure'),
     Output('headphone-name', 'children'),
     Output('cluster-badge', 'children')],
    [Input('umap-graph', 'hoverData'),
     Input('search-dropdown', 'value')]
)
def update_detail_view(hoverData, search_value):
    ctx = callback_context
    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    target_idx = None

    # 逻辑：搜索优先，悬停次之
    if trigger_id == 'search-dropdown' and search_value is not None:
        target_idx = search_value
    elif trigger_id == 'umap-graph' and hoverData:
        pt = hoverData['points'][0]
        if 'customdata' in pt:
            target_idx = int(pt['customdata'][0])
        else:
            # 兼容性 Fallback
            t_name = pt.get('hovertext', None)
            if t_name:
                matches = df_plot[df_plot['Name'] == t_name]
                if not matches.empty:
                    target_idx = matches.index[0]
    elif search_value is not None:
        target_idx = search_value

    if target_idx is None:
        return no_update, "Select a Headphone", ""

    try:
        curve = X_raw[target_idx]
        name_display = df_plot.iloc[target_idx]['Name']
        label = df_plot.iloc[target_idx]['Label']

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=freq_axis, y=curve, mode='lines', name='Response',
            line=dict(color='#d62728', width=2.5)
        ))
        fig.add_shape(type="line", x0=20, y0=0, x1=20000, y1=0,
                      line=dict(color="black", dash="dash", width=1))

        fig.update_layout(
            margin=dict(l=40, r=20, t=30, b=40),
            height=350,
            xaxis=dict(type="log", range=[np.log10(20), np.log10(20000)], title="Frequency (Hz)", gridcolor='#e0e0e0'),
            yaxis=dict(range=[min(curve) - 5, max(curve) + 5], title="dB", gridcolor='#e0e0e0'),
            plot_bgcolor="white", paper_bgcolor="#f9f9f9", showlegend=False,
            title=dict(text="Frequency Response", font=dict(size=12, color='#888'), x=0.05, y=0.95)
        )
        # 背景装饰
        fig.add_vrect(x0=20, x1=60, fillcolor="grey", opacity=0.1, layer="below")
        fig.add_vrect(x0=2000, x1=5000, fillcolor="orange", opacity=0.05, layer="below")

        badge = html.Span(
            label,
            style={'background-color': '#e0e0e0', 'padding': '5px 12px', 'border-radius': '15px',
                   'font-size': '12px', 'font-weight': 'bold', 'color': '#555', 'border': '1px solid #ccc'}
        )
        return fig, name_display, badge

    except Exception as e:
        print(f"Error in detail view: {e}")
        return no_update, no_update, no_update


# ==========================================
# 9. 启动入口
# ==========================================
if __name__ == '__main__':
    # 生产环境 debug=False，host='0.0.0.0' 允许外网访问
    app.run(debug=False, host='0.0.0.0', port=8050)