Fase 1 — Comprensión del negocio
Esta es la base que justifica todo el proyecto ante el docente. Así queda planteado:
Problema central: Las empresas retail acumulan datos históricos de ventas pero no los explotan para tomar decisiones. No saben qué productos vender más, en qué época del año, ni cuánto esperan vender el próximo mes.
Objetivo general del proyecto: Construir un sistema de análisis y predicción de ventas retail que permita describir el comportamiento histórico, identificar patrones por categoría/región/temporada, y predecir las ventas de los próximos meses con modelos de machine learning.
Objetivos específicos (los 3 que van al informe):

Realizar un análisis exploratorio completo que identifique los productos, regiones y períodos de mayor y menor rendimiento.
Construir y comparar al menos 3 modelos predictivos (Random Forest, XGBoost y Prophet) para la predicción de ventas mensuales.
Desarrollar un dashboard interactivo en Plotly Dash con filtros por categoría, región y período que permita visualizar históricos y proyecciones.


Fase 2 — Comprensión de los datos
El dataset ideal para este proyecto es el Superstore Sales Dataset de Kaggle. Tiene todo lo que necesitas: casi 10.000 registros reales, variables de fecha, geografía, producto y métricas financieras (ventas, descuento, ganancia). Es el más usado en proyectos de análisis de ventas a nivel académico, perfectamente documentado.
Las 21 variables más relevantes que vas a usar:
VariableTipoDescripciónOrder DateFechaFecha del pedido (2014–2017)SalesNuméricoMonto de venta en USD — variable objetivoProfitNuméricoGanancia por pedidoDiscountNuméricoDescuento aplicado (0.0–0.8)QuantityEnteroUnidades vendidasCategoryCategóricoFurniture / Office Supplies / TechnologySub-CategoryCategórico17 subcategoríasRegionCategóricoEast / West / Central / SouthStateCategórico49 estados de EE.UU.SegmentCategóricoConsumer / Corporate / Home Office

Siguiente paso
Ahora vamos con la Fase 3 — Preparación de datos y el notebook completo. Dime cómo prefieres que avancemos:
¿Quieres que te genere el notebook .ipynb completo con todo el código de limpieza, EDA y modelado listo para ejecutar? O prefieres que vayamos fase por fase para que entiendas cada bloque antes de continuar.