import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster
from sklearn.cluster import KMeans
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from geopy.distance import geodesic
from scipy.spatial.distance import cdist
import itertools
from datetime import datetime
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment

class OptimizadorRutasMedicas:
    def __init__(self, archivo_excel):
        # Leer el archivo correctamente
        self.df = pd.read_excel(archivo_excel, sheet_name='Comalcalco')
        
        # El ORIGEN es el hospital (fila 0)
        self.origen = self.df.iloc[0]
        print(f"Origen: {self.origen['Origen']}")
        
        # Los DESTINOS son desde la fila 1 en adelante
        self.destinos = self.df.iloc[1:].copy()
        
        self.capacidad_vehiculo = 7360
        self.costo_km = 11.69
        self.num_clusters = 4
        self.origen_lat, self.origen_lon = 18.263989421987148, -93.22813521263194
        
    def procesar_datos_completos(self):
        """Procesa TODOS los datos correctamente"""
        print("Procesando TODOS los centros de salud...")
        
        # Extraer coordenadas de todos los destinos
        def extraer_coordenadas(texto):
            try:
                if pd.isna(texto):
                    return None, None
                texto_str = str(texto).strip()
                if ',' in texto_str:
                    partes = texto_str.split(',')
                    if len(partes) >= 2:
                        lat = float(partes[0].strip())
                        lon = float(partes[1].strip())
                        return lat, lon
                return None, None
            except Exception as e:
                print(f"Error procesando coordenadas: {e}")
                return None, None
        
        # Procesar los destinos
        self.destinos.loc[:, 'Lat'] = self.destinos['Latitud y Longitud'].apply(
            lambda x: extraer_coordenadas(x)[0] if extraer_coordenadas(x) else None
        )
        self.destinos.loc[:, 'Lon'] = self.destinos['Latitud y Longitud'].apply(
            lambda x: extraer_coordenadas(x)[1] if extraer_coordenadas(x) else None
        )
        
        # Calcular demanda trimestral para destinos
        self.destinos.loc[:, 'Demanda_Trimestral'] = self.destinos['Demanda Anual 2025 (Unidades)'] / 4
        
        # Todos los centros son los destinos
        self.centros_validos = self.destinos.dropna(subset=['Lat', 'Lon']).copy().reset_index(drop=True)
        
        # Verificar coordenadas faltantes
        faltantes = self.destinos[self.destinos['Lat'].isna() | self.destinos['Lon'].isna()]
        if len(faltantes) > 0:
            print(f"⚠️  Centros sin coordenadas válidas:")
            for idx, row in faltantes.iterrows():
                print(f"   {row['Clave']}: {row['Destino']}")
        
        # Verificar demanda total
        demanda_total = self.centros_validos['Demanda Anual 2025 (Unidades)'].sum()
        print(f"\n📊 Demanda total anual procesada: {demanda_total} unidades")
        print(f"📊 Número total de centros: {len(self.centros_validos)}")
        
        if abs(demanda_total - 85424) > 100:
            print(f"⚠️  ADVERTENCIA: La demanda esperada es 85,424 unidades")
        
        return self.centros_validos
    
    def construir_matriz_costos(self):
        """Construye matriz de costos para todos los centros válidos"""
        print("Construyendo matriz de costos...")
        
        n_destinos = len(self.centros_validos)
        print(f"Procesando {n_destinos} centros para matriz de costos")
        
        # Matrices de distancia y tiempo
        self.matriz_distancia = np.zeros((n_destinos, n_destinos))
        self.matriz_tiempo = np.zeros((n_destinos, n_destinos))
        
        # Coordenadas de todos los centros válidos
        coords_centros = list(zip(self.centros_validos['Lat'], self.centros_validos['Lon']))
        
        # Calcular matriz de distancias
        for i in range(n_destinos):
            for j in range(i + 1, n_destinos):
                try:
                    distancia = geodesic(coords_centros[i], coords_centros[j]).km * 1.3
                    tiempo = distancia / 40
                    
                    self.matriz_distancia[i, j] = distancia
                    self.matriz_distancia[j, i] = distancia
                    self.matriz_tiempo[i, j] = tiempo
                    self.matriz_tiempo[j, i] = tiempo
                except Exception as e:
                    continue
        
        # Distancias desde el origen (hospital) to each center
        origen_coord = (self.origen_lat, self.origen_lon)
        self.distancias_origen = []
        for i in range(n_destinos):
            try:
                distancia = geodesic(origen_coord, coords_centros[i]).km * 1.3
                self.distancias_origen.append(distancia)
            except Exception as e:
                self.distancias_origen.append(0)
        
        print("✅ Matriz de costos construida exitosamente")
        return self.matriz_distancia, self.matriz_tiempo
    
    def agrupar_clusters(self):
        """Agrupa centros con algoritmo optimizado"""
        print("Agrupando clusters...")
        
        # Usar K-means
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42, n_init=20)
        self.centros_validos.loc[:, 'Cluster'] = kmeans.fit_predict(self.centros_validos[['Lat', 'Lon']].values)
        
        # Visualización
        plt.figure(figsize=(14, 10))
        colors = ['blue', 'green', 'red', 'purple', 'orange', 'brown']
        
        for cluster in range(self.num_clusters):
            cluster_data = self.centros_validos[self.centros_validos['Cluster'] == cluster]
            if len(cluster_data) > 0:
                plt.scatter(cluster_data['Lon'], cluster_data['Lat'], 
                          c=colors[cluster], label=f'Cluster {cluster}', 
                          s=100, alpha=0.8, edgecolors='black')
        
        # Origen (Hospital)
        plt.scatter(self.origen_lon, self.origen_lat, c='gold', 
                   marker='*', s=400, label='Hospital Origen', edgecolors='black')
        
        plt.xlabel('Longitud', fontsize=12)
        plt.ylabel('Latitud', fontsize=12)
        plt.title('Clusters de Centros de Salud - Comalcalco', fontsize=14)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('clusters_centros_salud.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Estadísticas
        print("\n📈 Distribución de clusters:")
        for cluster in range(self.num_clusters):
            cluster_data = self.centros_validos[self.centros_validos['Cluster'] == cluster]
            demanda = cluster_data['Demanda_Trimestral'].sum()
            print(f"  Cluster {cluster}: {len(cluster_data)} centros, Demanda: {demanda:.0f} unidades")
        
        return self.centros_validos
    
    def optimizar_ruta_cluster(self, cluster_idx):
        """Optimiza ruta para un cluster"""
        cluster_data = self.centros_validos[self.centros_validos['Cluster'] == cluster_idx].copy()
        cluster_indices = cluster_data.index.tolist()  # Índices globales
        
        if len(cluster_data) <= 1:
            return list(range(len(cluster_data))), 0
        
        # Algoritmo del vecino más cercano
        def vecino_mas_cercano(punto_inicial):
            visitados = set([punto_inicial])
            ruta = [punto_inicial]
            
            # Obtener índice global del punto inicial
            idx_global_inicial = cluster_indices[punto_inicial]
            costo_total = self.distancias_origen[idx_global_inicial]
            
            current = punto_inicial
            
            while len(visitados) < len(cluster_data):
                distancias = []
                for vecino in range(len(cluster_data)):
                    if vecino not in visitados:
                        # Obtener índices globales
                        idx_global_actual = cluster_indices[current]
                        idx_global_vecino = cluster_indices[vecino]
                        distancia = self.matriz_distancia[idx_global_actual, idx_global_vecino]
                        distancias.append((vecino, distancia))
                
                if not distancias:
                    break
                
                vecino, distancia = min(distancias, key=lambda x: x[1])
                ruta.append(vecino)
                visitados.add(vecino)
                costo_total += distancia
                current = vecino
            
            # Regresar al origen desde el último punto
            idx_global_ultimo = cluster_indices[current]
            costo_total += self.distancias_origen[idx_global_ultimo]
            
            return ruta, costo_total
        
        # Probar desde diferentes puntos
        mejor_ruta = None
        mejor_costo = float('inf')
        
        for punto_inicial in range(min(3, len(cluster_data))):
            ruta, costo = vecino_mas_cercano(punto_inicial)
            if costo < mejor_costo:
                mejor_ruta = ruta
                mejor_costo = costo
        
        return mejor_ruta, mejor_costo * self.costo_km
    
    def generar_rutas_trimestrales(self):
        """Genera rutas para cada trimestre"""
        print("Generando rutas trimestrales...")
        
        self.rutas_optimizadas = {}
        self.costos_trimestrales = {}
        
        for trimestre in range(4):
            print(f"\n📅 Trimestre {trimestre + 1}:")
            
            rutas_trimestre = {}
            costo_total_trimestre = 0
            
            for cluster in range(self.num_clusters):
                print(f"  🔄 Optimizando cluster {cluster}...")
                ruta_optima, costo = self.optimizar_ruta_cluster(cluster)
                
                cluster_data = self.centros_validos[self.centros_validos['Cluster'] == cluster]
                
                rutas_trimestre[cluster] = {
                    'ruta': ruta_optima,
                    'costo': costo,
                    'centros': cluster_data,
                    'demanda_total': cluster_data['Demanda_Trimestral'].sum()
                }
                
                costo_total_trimestre += costo
                print(f"    ✅ Costo: ${costo:.2f}, Centros: {len(cluster_data)}, Demanda: {cluster_data['Demanda_Trimestral'].sum():.0f}")
            
            self.rutas_optimizadas[trimestre] = rutas_trimestre
            self.costos_trimestrales[trimestre] = costo_total_trimestre
        
        return self.rutas_optimizadas, self.costos_trimestrales
    
    def crear_mapa_interactivo(self, trimestre):
        """Crea mapa HTML interactivo"""
        print(f"Creando mapa para trimestre {trimestre + 1}...")
        
        mapa = folium.Map(
            location=[self.origen_lat, self.origen_lon],
            zoom_start=12,
            tiles='OpenStreetMap'
        )
        
        # Marcar origen (Hospital)
        folium.Marker(
            [self.origen_lat, self.origen_lon],
            popup='🏥 Hospital General Dr. Desiderio G. Rosado Carbajal',
            icon=folium.Icon(color='red', icon='hospital', prefix='fa'),
            tooltip='ORIGEN'
        ).add_to(mapa)
        
        # Colores para clusters
        colores = ['blue', 'green', 'purple', 'orange']
        
        for cluster_idx, datos_cluster in self.rutas_optimizadas[trimestre].items():
            color = colores[cluster_idx % len(colores)]
            
            # Dibujar ruta
            puntos_ruta = [(self.origen_lat, self.origen_lon)]
            
            for orden, punto_idx in enumerate(datos_cluster['ruta']):
                centro = datos_cluster['centros'].iloc[punto_idx]
                puntos_ruta.append((centro['Lat'], centro['Lon']))
                
                folium.Marker(
                    [centro['Lat'], centro['Lon']],
                    popup=f"🏥 {centro['Destino']}\n🔢 Orden: {orden + 1}\n📦 Demanda: {centro['Demanda_Trimestral']:.0f}",
                    icon=folium.Icon(color=color, icon='medkit', prefix='fa'),
                    tooltip=f"Cluster {cluster_idx}"
                ).add_to(mapa)
            
            puntos_ruta.append((self.origen_lat, self.origen_lon))
            
            folium.PolyLine(
                puntos_ruta,
                color=color,
                weight=4,
                opacity=0.7,
                popup=f'Cluster {cluster_idx} - ${datos_cluster["costo"]:.2f}'
            ).add_to(mapa)
        
        # Guardar mapa
        nombre_archivo = f"ruta_trimestre_{trimestre+1}.html"
        mapa.save(nombre_archivo)
        print(f"✅ Mapa guardado: {nombre_archivo}")
        
        return mapa
    
    def generar_reportes_excel(self):
        """Genera reportes detallados en Excel"""
        print("📊 Generando reportes en Excel...")
        
        # Crear workbook de Excel
        wb = Workbook()
        
        # 1. Reporte detallado de rutas
        ws_detalle = wb.active
        ws_detalle.title = "Rutas Detalladas"
        
        # Encabezados
        headers = ['Trimestre', 'Cluster', 'Orden', 'Clave', 'Centro de Salud', 
                  'Latitud', 'Longitud', 'Demanda Anual', 'Demanda Trimestral', 'Distancia (km)', 'Costo']
        
        for col, header in enumerate(headers, 1):
            ws_detalle.cell(row=1, column=col, value=header).font = Font(bold=True)
        
        row = 2
        for trimestre in range(4):
            for cluster_idx, datos_cluster in self.rutas_optimizadas[trimestre].items():
                cluster_data = datos_cluster['centros']
                cluster_indices = cluster_data.index.tolist()
                
                for orden, punto_idx in enumerate(datos_cluster['ruta']):
                    centro = cluster_data.iloc[punto_idx]
                    
                    ws_detalle.cell(row=row, column=1, value=trimestre + 1)
                    ws_detalle.cell(row=row, column=2, value=cluster_idx)
                    ws_detalle.cell(row=row, column=3, value=orden + 1)
                    ws_detalle.cell(row=row, column=4, value=centro['Clave'])
                    ws_detalle.cell(row=row, column=5, value=centro['Destino'])
                    ws_detalle.cell(row=row, column=6, value=centro['Lat'])
                    ws_detalle.cell(row=row, column=7, value=centro['Lon'])
                    ws_detalle.cell(row=row, column=8, value=centro['Demanda Anual 2025 (Unidades)'])
                    ws_detalle.cell(row=row, column=9, value=centro['Demanda_Trimestral'])
                    
                    # Calcular distancia aproximada
                    if orden == 0:
                        idx_global = cluster_indices[punto_idx]
                        distancia = self.distancias_origen[idx_global]
                    else:
                        idx_actual = cluster_indices[punto_idx]
                        idx_previo = cluster_indices[datos_cluster['ruta'][orden-1]]
                        distancia = self.matriz_distancia[idx_previo, idx_actual]
                    
                    ws_detalle.cell(row=row, column=10, value=distancia)
                    ws_detalle.cell(row=row, column=11, value=distancia * self.costo_km)
                    
                    row += 1
        
        # 2. Resumen por trimestre
        ws_resumen = wb.create_sheet("Resumen Trimestral")
        
        resumen_headers = ['Trimestre', 'Total Centros', 'Demanda Total Anual', 'Demanda Total Trimestral', 
                          'Distancia Total (km)', 'Costo Total', 'Costo Promedio por Unidad']
        
        for col, header in enumerate(resumen_headers, 1):
            ws_resumen.cell(row=1, column=col, value=header).font = Font(bold=True)
        
        row = 2
        for trimestre in range(4):
            trimestre_data = self.rutas_optimizadas[trimestre]
            total_centros = sum(len(data['centros']) for data in trimestre_data.values())
            demanda_anual_total = sum(data['centros']['Demanda Anual 2025 (Unidades)'].sum() for data in trimestre_data.values())
            demanda_trimestral_total = sum(data['demanda_total'] for data in trimestre_data.values())
            costo_total = sum(data['costo'] for data in trimestre_data.values())
            distancia_total = costo_total / self.costo_km
            
            ws_resumen.cell(row=row, column=1, value=trimestre + 1)
            ws_resumen.cell(row=row, column=2, value=total_centros)
            ws_resumen.cell(row=row, column=3, value=demanda_anual_total)
            ws_resumen.cell(row=row, column=4, value=demanda_trimestral_total)
            ws_resumen.cell(row=row, column=5, value=distancia_total)
            ws_resumen.cell(row=row, column=6, value=costo_total)
            ws_resumen.cell(row=row, column=7, value=costo_total / demanda_trimestral_total if demanda_trimestral_total > 0 else 0)
            
            row += 1
        
        # 3. Resumen por cluster
        ws_cluster = wb.create_sheet("Resumen por Cluster")
        
        cluster_headers = ['Trimestre', 'Cluster', 'Centros', 'Demanda Anual', 'Demanda Trimestral', 'Costo']
        
        for col, header in enumerate(cluster_headers, 1):
            ws_cluster.cell(row=1, column=col, value=header).font = Font(bold=True)
        
        row = 2
        for trimestre in range(4):
            for cluster_idx, datos_cluster in self.rutas_optimizadas[trimestre].items():
                ws_cluster.cell(row=row, column=1, value=trimestre + 1)
                ws_cluster.cell(row=row, column=2, value=cluster_idx)
                ws_cluster.cell(row=row, column=3, value=len(datos_cluster['centros']))
                ws_cluster.cell(row=row, column=4, value=datos_cluster['centros']['Demanda Anual 2025 (Unidades)'].sum())
                ws_cluster.cell(row=row, column=5, value=datos_cluster['demanda_total'])
                ws_cluster.cell(row=row, column=6, value=datos_cluster['costo'])
                
                row += 1
        
        # Guardar archivo Excel
        wb.save("reporte_rutas_optimizadas.xlsx")
        print("✅ Reporte Excel generado: reporte_rutas_optimizadas.xlsx")
        
        return wb
    
    def ejecutar_optimizacion_completa(self):
        """Ejecuta todo el proceso de optimización"""
        print("=" * 60)
        print("SISTEMA DE OPTIMIZACIÓN DE RUTAS MÉDICAS")
        print("=" * 60)
        
        try:
            self.procesar_datos_completos()
            self.construir_matriz_costos()
            self.agrupar_clusters()
            rutas, costos = self.generar_rutas_trimestrales()
            
            # Generar mapas
            for trimestre in range(4):
                self.crear_mapa_interactivo(trimestre)
            
            # Generar reportes Excel
            self.generar_reportes_excel()
            
            # Resumen final
            print("\n" + "=" * 60)
            print("OPTIMIZACIÓN COMPLETADA EXITOSAMENTE")
            print("=" * 60)
            
            costo_total = sum(costos.values())
            demanda_total = self.centros_validos['Demanda Anual 2025 (Unidades)'].sum()
            
            print(f"Demanda total anual: {demanda_total:,} unidades")
            print(f"Costo total anual: ${costo_total:,.2f} MXN")
            print(f"Costo por unidad: ${costo_total/demanda_total:.2f} MXN")
            
            return rutas, costos
            
        except Exception as e:
            print(f"Error durante la optimización: {e}")
            import traceback
            traceback.print_exc()
            return None, None

# Ejecución principal
if __name__ == "__main__":
    try:
        print("Iniciando optimización de rutas médicas...")
        optimizador = OptimizadorRutasMedicas('TABLA_VARIABLES.xlsx')
        rutas, costos = optimizador.ejecutar_optimizacion_completa()
        
        if rutas is not None:
            print("\nArchivos generados:")
            print("- clusters_centros_salud.png")
            for i in range(4):
                print(f"- ruta_trimestre_{i+1}.html")
            print("- reporte_rutas_optimizadas.xlsx (con 3 hojas de reportes)")
        
    except Exception as e:
        print(f"Error inicial: {e}")
        print("Verifica que el archivo TABLA_VARIABLES.xlsx esté en la carpeta")