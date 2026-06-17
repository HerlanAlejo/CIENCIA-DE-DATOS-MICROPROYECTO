# -*- coding: utf-8 -*-
"""
Dashboard de Analisis y Prediccion de Ventas - Superstore Dataset
Proyecto de microproyecto de Ciencia de Datos - CRISP-DM Fase 8
Autor: Herlan - UNIFRANZ 2026

Ejecutar con:
    conda activate prophet_env
    cd proyecto_ventas/dashboard
    python app.py

Luego abrir en el navegador: http://127.0.0.1:8050
"""

import os
import json
import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

import xgboost as xgb
import shap


# ════════════════════════════════════════════════════════════════
# 1. CONFIGURACION Y RUTAS
# ════════════════════════════════════════════════════════════════

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Paleta corporativa del proyecto
COLOR_PRIMARY = "#1565C0"
COLOR_PRIMARY_LIGHT = "#B5D4F4"
COLOR_BACKGROUND = "#F5F7FA"
COLOR_SUCCESS = "#3B6D11"
COLOR_DANGER = "#A32D2D"
COLOR_WARNING = "#BA7517"
COLOR_TEXT = "#1A1A1A"
COLOR_MUTED = "#5F5E5A"

CATEGORY_COLORS = {
    "Furniture": "#BA7517",
    "Office Supplies": "#3B6D11",
    "Technology": "#1565C0",
}

PLOTLY_TEMPLATE = "plotly_white"


# ════════════════════════════════════════════════════════════════
# 2. CARGA DE DATOS Y MODELOS
# ════════════════════════════════════════════════════════════════

df = pd.read_csv(
    os.path.join(DATA_DIR, "superstore_preparado.csv"),
    encoding="utf-8-sig",
    parse_dates=["Order Date", "Ship Date"],
)
df["MonthStart"] = df["Order Date"].dt.to_period("M").dt.to_timestamp()

ts_forecast = pd.read_csv(
    os.path.join(DATA_DIR, "prophet_forecast.csv"), parse_dates=["ds"]
)
ts_historico = pd.read_csv(
    os.path.join(DATA_DIR, "serie_temporal_mensual.csv"), parse_dates=["ds"]
)

with open(os.path.join(MODELS_DIR, "random_forest_model.pkl"), "rb") as f:
    rf_model = pickle.load(f)

xgb_model = xgb.XGBRegressor()
xgb_model.load_model(os.path.join(MODELS_DIR, "xgboost_model.json"))

with open(os.path.join(MODELS_DIR, "resultados_modelos.json"), "r", encoding="utf-8") as f:
    resultados = json.load(f)

FEATURES = resultados["features"]

# Metricas de cross-validation de la Fase 6 (mas robustas que el split unico)
# Estos valores se calcularon en el notebook 05_evaluacion.ipynb
CV_METRICS = {
    "random_forest": {"mae_mean": 199.19, "mae_std": 8.07, "r2_mean": 0.063},
    "xgboost": {"mae_mean": 228.26, "mae_std": 9.10, "r2_mean": -0.097},
}

# Explainer SHAP (se calcula una vez al iniciar la app, sobre una muestra)
np.random.seed(42)
_sample_idx = np.random.choice(df.index, size=300, replace=False)
X_shap_sample = df.loc[_sample_idx, FEATURES]
shap_explainer = shap.TreeExplainer(rf_model)

# Diccionarios de codificacion (deben coincidir con el LabelEncoder de la Fase 3)
CATEGORIES = sorted(df["Category"].unique())
SUBCATEGORIES = sorted(df["Sub-Category"].unique())
REGIONS = sorted(df["Region"].unique())
SEGMENTS = sorted(df["Segment"].unique())
SHIP_MODES = sorted(df["Ship Mode"].unique())

cat_map = {v: i for i, v in enumerate(sorted(df["Category"].unique()))}
subcat_map = {v: i for i, v in enumerate(sorted(df["Sub-Category"].unique()))}
region_map = {v: i for i, v in enumerate(sorted(df["Region"].unique()))}
segment_map = {v: i for i, v in enumerate(sorted(df["Segment"].unique()))}
shipmode_map = {v: i for i, v in enumerate(sorted(df["Ship Mode"].unique()))}


# ════════════════════════════════════════════════════════════════
# 3. FUNCIONES AUXILIARES DE GRAFICOS
# ════════════════════════════════════════════════════════════════

def kpi_card(titulo, valor, icono, color=COLOR_PRIMARY, delta=None):
    children = [
        html.Div(
            [
                html.I(className=f"bi {icono}", style={"fontSize": "22px", "color": color}),
            ],
            style={"marginBottom": "8px"},
        ),
        html.Div(valor, style={"fontSize": "26px", "fontWeight": "600", "color": COLOR_TEXT}),
        html.Div(titulo, style={"fontSize": "13px", "color": COLOR_MUTED, "marginTop": "2px"}),
    ]
    if delta:
        children.append(
            html.Div(
                delta,
                style={
                    "fontSize": "12px",
                    "color": COLOR_SUCCESS if "+" in delta else COLOR_DANGER,
                    "marginTop": "4px",
                    "fontWeight": "500",
                },
            )
        )
    return dbc.Card(
        dbc.CardBody(children),
        style={
            "borderRadius": "12px",
            "border": "1px solid #E3E6EA",
            "boxShadow": "0 1px 3px rgba(0,0,0,0.04)",
            "height": "100%",
        },
    )


def filtrar_datos(fecha_ini, fecha_fin, categorias, regiones, segmentos):
    dff = df.copy()
    if fecha_ini and fecha_fin:
        dff = dff[(dff["Order Date"] >= fecha_ini) & (dff["Order Date"] <= fecha_fin)]
    if categorias:
        dff = dff[dff["Category"].isin(categorias)]
    if regiones:
        dff = dff[dff["Region"].isin(regiones)]
    if segmentos:
        dff = dff[dff["Segment"].isin(segmentos)]
    return dff


# ════════════════════════════════════════════════════════════════
# 4. INICIALIZACION DE LA APP
# ════════════════════════════════════════════════════════════════

app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.FLATLY,
        "https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css",
    ],
    title="SIPA Ventas | Superstore Analytics",
    suppress_callback_exceptions=True,
)

SIDEBAR_STYLE = {
    "backgroundColor": "#FFFFFF",
    "borderRight": "1px solid #E3E6EA",
    "padding": "24px 18px",
    "height": "100vh",
    "position": "fixed",
    "width": "260px",
    "overflowY": "auto",
}

CONTENT_STYLE = {
    "marginLeft": "260px",
    "padding": "28px 32px",
    "backgroundColor": COLOR_BACKGROUND,
    "minHeight": "100vh",
}


# ── SIDEBAR (filtros globales) ──
sidebar = html.Div(
    [
        html.Div(
            [
                html.I(className="bi bi-bar-chart-line-fill", style={"fontSize": "24px", "color": COLOR_PRIMARY}),
                html.Span(" SIPA Ventas", style={"fontSize": "18px", "fontWeight": "600", "marginLeft": "8px"}),
            ],
            style={"marginBottom": "4px", "display": "flex", "alignItems": "center"},
        ),
        html.Div("Superstore Analytics", style={"fontSize": "12px", "color": COLOR_MUTED, "marginBottom": "28px"}),

        html.Label("Rango de fechas", style={"fontSize": "12px", "fontWeight": "600", "color": COLOR_MUTED}),
        dcc.DatePickerRange(
            id="filtro-fechas",
            min_date_allowed=df["Order Date"].min(),
            max_date_allowed=df["Order Date"].max(),
            start_date=df["Order Date"].min(),
            end_date=df["Order Date"].max(),
            display_format="DD/MM/YYYY",
            style={"fontSize": "11px", "marginBottom": "20px", "width": "100%"},
        ),

        html.Label("Categoría", style={"fontSize": "12px", "fontWeight": "600", "color": COLOR_MUTED, "marginTop": "12px"}),
        dcc.Dropdown(
            id="filtro-categoria",
            options=[{"label": c, "value": c} for c in CATEGORIES],
            multi=True,
            placeholder="Todas",
            style={"marginBottom": "20px", "fontSize": "13px"},
        ),

        html.Label("Región", style={"fontSize": "12px", "fontWeight": "600", "color": COLOR_MUTED}),
        dcc.Dropdown(
            id="filtro-region",
            options=[{"label": r, "value": r} for r in REGIONS],
            multi=True,
            placeholder="Todas",
            style={"marginBottom": "20px", "fontSize": "13px"},
        ),

        html.Label("Segmento", style={"fontSize": "12px", "fontWeight": "600", "color": COLOR_MUTED}),
        dcc.Dropdown(
            id="filtro-segmento",
            options=[{"label": s, "value": s} for s in SEGMENTS],
            multi=True,
            placeholder="Todos",
            style={"marginBottom": "24px", "fontSize": "13px"},
        ),

        html.Hr(),
        html.Div(
            [
                html.I(className="bi bi-mortarboard", style={"color": COLOR_MUTED, "marginRight": "6px"}),
                html.Span("UNIFRANZ · 2026", style={"fontSize": "11px", "color": COLOR_MUTED}),
            ],
            style={"marginTop": "16px"},
        ),
        html.Div(
            "Proyecto: predicción de ventas Superstore",
            style={"fontSize": "11px", "color": COLOR_MUTED, "marginTop": "4px"},
        ),
    ],
    style=SIDEBAR_STYLE,
)


# ── TAB 1: RESUMEN EJECUTIVO ──
tab1_content = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(html.Div(id="kpi-ventas"), md=3),
                dbc.Col(html.Div(id="kpi-ganancia"), md=3),
                dbc.Col(html.Div(id="kpi-margen"), md=3),
                dbc.Col(html.Div(id="kpi-pedidos"), md=3),
            ],
            className="mb-4 g-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Evolución mensual de ventas", style={"fontWeight": "600", "marginBottom": "8px"}),
                                dcc.Graph(id="grafico-serie-temporal", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=8,
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Ventas por categoría", style={"fontWeight": "600", "marginBottom": "8px"}),
                                dcc.Graph(id="grafico-categoria-pie", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=4,
                ),
            ],
            className="mb-4 g-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Ventas y ganancia por región", style={"fontWeight": "600", "marginBottom": "8px"}),
                                dcc.Graph(id="grafico-region-barras", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=12,
                ),
            ],
            className="g-3",
        ),
    ]
)


# ── TAB 2: EXPLORACION EDA ──
tab2_content = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Ventas por región × categoría", style={"fontWeight": "600", "marginBottom": "8px"}),
                                dcc.Graph(id="grafico-heatmap-region-cat", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=6,
                ),
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Top 10 productos por ventas", style={"fontWeight": "600", "marginBottom": "8px"}),
                                dcc.Graph(id="grafico-top-productos", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=6,
                ),
            ],
            className="mb-4 g-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div(
                                    "Descuento vs ganancia — hallazgo clave del proyecto",
                                    style={"fontWeight": "600", "marginBottom": "4px"},
                                ),
                                html.Div(
                                    "A partir de ~20% de descuento, la ganancia promedio se vuelve negativa.",
                                    style={"fontSize": "12px", "color": COLOR_MUTED, "marginBottom": "8px"},
                                ),
                                dcc.Graph(id="grafico-descuento-ganancia", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=12,
                ),
            ],
            className="g-3",
        ),
    ]
)


# ── TAB 3: PREDICCION (PROPHET) ──
tab3_content = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div(
                                    "Proyección de ventas — próximos 6 meses (Prophet)",
                                    style={"fontWeight": "600", "marginBottom": "4px"},
                                ),
                                html.Div(
                                    "MAPE de validación: 19.76% (walk-forward: 23.77%)",
                                    style={"fontSize": "12px", "color": COLOR_MUTED, "marginBottom": "10px"},
                                ),
                                dcc.Graph(id="grafico-prophet-forecast", config={"displayModeBar": False}),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=12,
                ),
            ],
            className="mb-4 g-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Tabla de proyección detallada", style={"fontWeight": "600", "marginBottom": "8px"}),
                                html.Div(id="tabla-forecast"),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=12,
                ),
            ],
            className="g-3",
        ),
    ]
)


# ── TAB 4: SIMULADOR DE PEDIDO ──
tab4_content = html.Div(
    [
        dbc.Row(
            [
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody(
                            [
                                html.Div("Simulador de pedido", style={"fontWeight": "600", "marginBottom": "12px"}),

                                html.Label("Categoría", style={"fontSize": "12px", "fontWeight": "600"}),
                                dcc.Dropdown(
                                    id="sim-categoria",
                                    options=[{"label": c, "value": c} for c in CATEGORIES],
                                    value=CATEGORIES[0],
                                    style={"marginBottom": "14px"},
                                ),

                                html.Label("Sub-categoría", style={"fontSize": "12px", "fontWeight": "600"}),
                                dcc.Dropdown(
                                    id="sim-subcategoria",
                                    options=[{"label": s, "value": s} for s in SUBCATEGORIES],
                                    value=SUBCATEGORIES[0],
                                    style={"marginBottom": "14px"},
                                ),

                                html.Label("Región", style={"fontSize": "12px", "fontWeight": "600"}),
                                dcc.Dropdown(
                                    id="sim-region",
                                    options=[{"label": r, "value": r} for r in REGIONS],
                                    value=REGIONS[0],
                                    style={"marginBottom": "14px"},
                                ),

                                html.Label("Segmento", style={"fontSize": "12px", "fontWeight": "600"}),
                                dcc.Dropdown(
                                    id="sim-segmento",
                                    options=[{"label": s, "value": s} for s in SEGMENTS],
                                    value=SEGMENTS[0],
                                    style={"marginBottom": "14px"},
                                ),

                                html.Label("Modo de envío", style={"fontSize": "12px", "fontWeight": "600"}),
                                dcc.Dropdown(
                                    id="sim-shipmode",
                                    options=[{"label": s, "value": s} for s in SHIP_MODES],
                                    value=SHIP_MODES[0],
                                    style={"marginBottom": "14px"},
                                ),

                                html.Label("Cantidad", style={"fontSize": "12px", "fontWeight": "600"}),
                                dcc.Slider(id="sim-cantidad", min=1, max=14, step=1, value=3,
                                           marks={i: str(i) for i in range(1, 15, 2)}),

                                html.Label("Descuento (%)", style={"fontSize": "12px", "fontWeight": "600", "marginTop": "14px"}),
                                dcc.Slider(id="sim-descuento", min=0, max=80, step=5, value=0,
                                           marks={i: f"{i}%" for i in range(0, 81, 20)}),

                                html.Button(
                                    "Calcular predicción",
                                    id="btn-predecir",
                                    n_clicks=0,
                                    style={
                                        "marginTop": "20px",
                                        "width": "100%",
                                        "backgroundColor": COLOR_PRIMARY,
                                        "color": "white",
                                        "border": "none",
                                        "borderRadius": "8px",
                                        "padding": "10px",
                                        "fontWeight": "600",
                                        "cursor": "pointer",
                                    },
                                ),
                            ]
                        ),
                        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                    ),
                    md=4,
                ),
                dbc.Col(
                    [
                        dbc.Row(
                            [
                                dbc.Col(html.Div(id="resultado-rf"), md=6),
                                dbc.Col(html.Div(id="resultado-xgb"), md=6),
                            ],
                            className="mb-3 g-3",
                        ),
                        dbc.Card(
                            dbc.CardBody(
                                [
                                    html.Div(
                                        "Explicación SHAP de esta predicción (Random Forest)",
                                        style={"fontWeight": "600", "marginBottom": "8px"},
                                    ),
                                    dcc.Graph(id="grafico-shap-waterfall", config={"displayModeBar": False}),
                                ]
                            ),
                            style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
                        ),
                    ],
                    md=8,
                ),
            ],
            className="g-3",
        ),
    ]
)


# ── LAYOUT PRINCIPAL ──
app.layout = html.Div(
    [
        sidebar,
        html.Div(
            [
                dcc.Tabs(
                    id="tabs-principal",
                    value="tab-1",
                    children=[
                        dcc.Tab(label="Resumen ejecutivo", value="tab-1"),
                        dcc.Tab(label="Exploración EDA", value="tab-2"),
                        dcc.Tab(label="Predicción (Prophet)", value="tab-3"),
                        dcc.Tab(label="Simulador de pedido", value="tab-4"),
                    ],
                    style={"marginBottom": "20px"},
                ),
                html.Div(id="contenido-tab"),
            ],
            style=CONTENT_STYLE,
        ),
    ]
)


# ════════════════════════════════════════════════════════════════
# 5. CALLBACKS
# ════════════════════════════════════════════════════════════════

@app.callback(Output("contenido-tab", "children"), Input("tabs-principal", "value"))
def render_tab(tab):
    return {
        "tab-1": tab1_content,
        "tab-2": tab2_content,
        "tab-3": tab3_content,
        "tab-4": tab4_content,
    }.get(tab, tab1_content)


# ── Callback: KPIs y graficos del Tab 1 ──
@app.callback(
    [
        Output("kpi-ventas", "children"),
        Output("kpi-ganancia", "children"),
        Output("kpi-margen", "children"),
        Output("kpi-pedidos", "children"),
        Output("grafico-serie-temporal", "figure"),
        Output("grafico-categoria-pie", "figure"),
        Output("grafico-region-barras", "figure"),
    ],
    [
        Input("filtro-fechas", "start_date"),
        Input("filtro-fechas", "end_date"),
        Input("filtro-categoria", "value"),
        Input("filtro-region", "value"),
        Input("filtro-segmento", "value"),
    ],
)
def actualizar_tab1(fecha_ini, fecha_fin, categorias, regiones, segmentos):
    dff = filtrar_datos(fecha_ini, fecha_fin, categorias, regiones, segmentos)

    total_ventas = dff["Sales"].sum()
    total_ganancia = dff["Profit"].sum()
    margen = (total_ganancia / total_ventas * 100) if total_ventas > 0 else 0
    n_pedidos = dff["Order ID"].nunique()

    kpi1 = kpi_card("Ventas totales", f"${total_ventas:,.0f}", "bi-cash-coin", COLOR_PRIMARY)
    kpi2 = kpi_card("Ganancia total", f"${total_ganancia:,.0f}", "bi-graph-up-arrow", COLOR_SUCCESS)
    kpi3 = kpi_card("Margen", f"{margen:.1f}%", "bi-percent", COLOR_WARNING)
    kpi4 = kpi_card("Pedidos", f"{n_pedidos:,}", "bi-receipt", COLOR_PRIMARY)

    # Serie temporal
    serie = dff.groupby("MonthStart")["Sales"].sum().reset_index()
    fig_serie = px.area(serie, x="MonthStart", y="Sales", template=PLOTLY_TEMPLATE)
    fig_serie.update_traces(line_color=COLOR_PRIMARY, fillcolor="rgba(21,101,192,0.12)")
    fig_serie.update_layout(
        margin=dict(l=10, r=10, t=10, b=10), height=320,
        xaxis_title="", yaxis_title="Ventas (USD)",
    )

    # Pie por categoria
    cat_data = dff.groupby("Category")["Sales"].sum().reset_index()
    fig_pie = px.pie(
        cat_data, names="Category", values="Sales", hole=0.45,
        color="Category", color_discrete_map=CATEGORY_COLORS, template=PLOTLY_TEMPLATE,
    )
    fig_pie.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=320, showlegend=True)

    # Barras region
    reg_data = dff.groupby("Region").agg(Ventas=("Sales", "sum"), Ganancia=("Profit", "sum")).reset_index()
    fig_region = go.Figure()
    fig_region.add_bar(x=reg_data["Region"], y=reg_data["Ventas"], name="Ventas", marker_color=COLOR_PRIMARY_LIGHT)
    fig_region.add_bar(x=reg_data["Region"], y=reg_data["Ganancia"], name="Ganancia", marker_color=COLOR_SUCCESS)
    fig_region.update_layout(
        barmode="group", template=PLOTLY_TEMPLATE,
        margin=dict(l=10, r=10, t=10, b=10), height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    return kpi1, kpi2, kpi3, kpi4, fig_serie, fig_pie, fig_region


# ── Callback: graficos del Tab 2 ──
@app.callback(
    [
        Output("grafico-heatmap-region-cat", "figure"),
        Output("grafico-top-productos", "figure"),
        Output("grafico-descuento-ganancia", "figure"),
    ],
    [
        Input("filtro-fechas", "start_date"),
        Input("filtro-fechas", "end_date"),
        Input("filtro-categoria", "value"),
        Input("filtro-region", "value"),
        Input("filtro-segmento", "value"),
    ],
)
def actualizar_tab2(fecha_ini, fecha_fin, categorias, regiones, segmentos):
    dff = filtrar_datos(fecha_ini, fecha_fin, categorias, regiones, segmentos)

    # Heatmap region x categoria
    pivot = dff.pivot_table(values="Sales", index="Region", columns="Category", aggfunc="sum").fillna(0)
    fig_heat = px.imshow(
        pivot, text_auto=".0f", color_continuous_scale="Blues", template=PLOTLY_TEMPLATE,
    )
    fig_heat.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340)

    # Top 10 productos
    top_prod = dff.groupby("Product Name")["Sales"].sum().nlargest(10).sort_values()
    fig_top = px.bar(
        top_prod, orientation="h",
        labels={"value": "Ventas (USD)", "Product Name": ""},
        template=PLOTLY_TEMPLATE,
    )
    fig_top.update_traces(marker_color=COLOR_PRIMARY)
    fig_top.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340, showlegend=False)
    fig_top.update_yaxes(tickfont=dict(size=10))

    # Descuento vs ganancia
    fig_disc = px.scatter(
        dff, x="Discount", y="Profit", color="Category",
        color_discrete_map=CATEGORY_COLORS, opacity=0.5, template=PLOTLY_TEMPLATE,
    )
    fig_disc.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_disc.add_vline(x=0.2, line_dash="dash", line_color=COLOR_WARNING,
                        annotation_text="20% descuento")
    fig_disc.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=380)

    return fig_heat, fig_top, fig_disc


# ── Callback: Tab 3 - Prophet ──
@app.callback(
    [Output("grafico-prophet-forecast", "figure"), Output("tabla-forecast", "children")],
    Input("tabs-principal", "value"),
)
def actualizar_tab3(_tab):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts_historico["ds"], y=ts_historico["y"],
        mode="lines+markers", name="Histórico real",
        line=dict(color=COLOR_PRIMARY, width=2), marker=dict(size=4),
    ))
    fig.add_trace(go.Scatter(
        x=ts_forecast["ds"], y=ts_forecast["yhat"],
        mode="lines", name="Predicción Prophet",
        line=dict(color=COLOR_DANGER, width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=pd.concat([ts_forecast["ds"], ts_forecast["ds"][::-1]]),
        y=pd.concat([ts_forecast["yhat_upper"], ts_forecast["yhat_lower"][::-1]]),
        fill="toself", fillcolor="rgba(163,45,45,0.12)",
        line=dict(color="rgba(255,255,255,0)"), name="Intervalo de confianza",
        showlegend=True,
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE, height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        yaxis_title="Ventas (USD)",
    )

    proy = ts_forecast[ts_forecast["ds"] > ts_historico["ds"].max()].copy()
    proy["Mes"] = proy["ds"].dt.strftime("%Y-%m")
    tabla = dbc.Table.from_dataframe(
        proy[["Mes", "yhat", "yhat_lower", "yhat_upper"]].round(0).rename(
            columns={"yhat": "Predicción", "yhat_lower": "Mínimo (80%)", "yhat_upper": "Máximo (80%)"}
        ),
        striped=True, bordered=False, hover=True, size="sm",
    )
    return fig, tabla


# ── Callback: Tab 4 - Simulador ──
@app.callback(
    [
        Output("resultado-rf", "children"),
        Output("resultado-xgb", "children"),
        Output("grafico-shap-waterfall", "figure"),
    ],
    Input("btn-predecir", "n_clicks"),
    [
        State("sim-categoria", "value"),
        State("sim-subcategoria", "value"),
        State("sim-region", "value"),
        State("sim-segmento", "value"),
        State("sim-shipmode", "value"),
        State("sim-cantidad", "value"),
        State("sim-descuento", "value"),
    ],
)
def predecir_pedido(n_clicks, categoria, subcategoria, region, segmento, shipmode, cantidad, descuento_pct):
    hoy = pd.Timestamp.today()
    descuento = descuento_pct / 100.0

    fila = pd.DataFrame([{
        "Year": hoy.year, "Month": hoy.month, "Quarter": hoy.quarter,
        "DayOfWeek": hoy.dayofweek, "WeekOfYear": int(hoy.isocalendar()[1]),
        "ShipDays": 4, "IsQuarterEnd": int(hoy.month in [3, 6, 9, 12]),
        "Quantity": cantidad, "Discount": descuento,
        "Category_enc": cat_map.get(categoria, 0),
        "Sub-Category_enc": subcat_map.get(subcategoria, 0),
        "Region_enc": region_map.get(region, 0),
        "Segment_enc": segment_map.get(segmento, 0),
        "Ship Mode_enc": shipmode_map.get(shipmode, 0),
    }])[FEATURES]

    pred_rf = rf_model.predict(fila)[0]
    pred_xgb = xgb_model.predict(fila)[0]

    card_rf = dbc.Card(
        dbc.CardBody([
            html.Div("Random Forest", style={"fontSize": "12px", "color": COLOR_MUTED, "fontWeight": "600"}),
            html.Div(f"${pred_rf:,.2f}", style={"fontSize": "28px", "fontWeight": "700", "color": COLOR_PRIMARY}),
            html.Div("Modelo recomendado (validación cruzada)", style={"fontSize": "11px", "color": COLOR_SUCCESS}),
        ]),
        style={"borderRadius": "12px", "border": f"2px solid {COLOR_PRIMARY}"},
    )
    card_xgb = dbc.Card(
        dbc.CardBody([
            html.Div("XGBoost", style={"fontSize": "12px", "color": COLOR_MUTED, "fontWeight": "600"}),
            html.Div(f"${pred_xgb:,.2f}", style={"fontSize": "28px", "fontWeight": "700", "color": COLOR_WARNING}),
            html.Div("Referencia comparativa", style={"fontSize": "11px", "color": COLOR_MUTED}),
        ]),
        style={"borderRadius": "12px", "border": "1px solid #E3E6EA"},
    )

    shap_vals = shap_explainer.shap_values(fila)[0]
    base_value = shap_explainer.expected_value
    if isinstance(base_value, (np.ndarray, list)):
        base_value = float(np.ravel(base_value)[0])

    orden = np.argsort(np.abs(shap_vals))[::-1]
    nombres_ordenados = [FEATURES[i] for i in orden]
    valores_ordenados = [shap_vals[i] for i in orden]
    colores = [COLOR_SUCCESS if v >= 0 else COLOR_DANGER for v in valores_ordenados]

    fig_shap = go.Figure(go.Bar(
        x=valores_ordenados, y=nombres_ordenados, orientation="h",
        marker_color=colores,
    ))
    fig_shap.add_vline(x=0, line_color="black", line_width=1)
    fig_shap.update_layout(
        template=PLOTLY_TEMPLATE, height=380,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title=f"Impacto SHAP en la predicción (base = ${base_value:,.0f})",
        yaxis=dict(autorange="reversed"),
    )

    return card_rf, card_xgb, fig_shap


# ════════════════════════════════════════════════════════════════
# 6. EJECUCION
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app.run(debug=True, port=8050)