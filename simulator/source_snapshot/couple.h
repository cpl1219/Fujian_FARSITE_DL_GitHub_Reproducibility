

#include <iostream>  
#include"ascii_grid.h"
# define M_PI 3.14159265358979323846
//#include <math.h>
//#define HAVE_GEOS
using namespace std;

//void WriteKmz(AsciiGrid<double>& Rate,//速度
//				AsciiGrid<double>& Dir,//方向
//				int kmzResolution,     //精度
//				std::string kmlFile,    //kzl文件位置
//				std::string kmzFile,    //kzm文件位置
//				std::string demFileName,//高程文件
//				std::string legFile,//设置图例文件         ./legFile.bmp
//				std::string dateTimeLegFile,//设置图例文件  ./dateTime.bmp
//				double googLineWidth  //1.0
//				);

struct windPolar
{
	windPolar(float _rate,float _angle)
	{
		rate=_rate;
		angle=_angle;
	}
	float rate;
	float angle;//degree
};
//#pragma warnind( disable: 4251 )
//#include "ogr_geos.h"
  
//读取栅格数据
//int main()  
//{  
//    const char* image_name = "E:/wind_fire/Wind_Fire/gdal_x86_lib/data/timg.bmp";  
//    GDALAllRegister();  
//    GDALDataset* poSrc = (GDALDataset*)GDALOpen(image_name, GA_ReadOnly);  
//    if (poSrc == nullptr) {  
//        std::cout << "input image error" << std::endl;  
//        return -1;  
//    }  
//  
//    int width_src = poSrc->GetRasterXSize();  
//    int height_src = poSrc->GetRasterYSize();  
//    int band_count_src = poSrc->GetRasterCount();  
//    fprintf(stderr, "width: %d, height: %d, bandCount: %d\n", width_src, height_src, band_count_src);  
//    GDALDataType  gdal_data_type = poSrc->GetRasterBand(1)->GetRasterDataType();  
//    int depth = GDALGetDataTypeSize((GDALDataType)gdal_data_type);  
//    fprintf(stderr, "depth: %d\n", depth);  
//  
//    GDALClose((GDALDatasetH)poSrc);  
//  
//    std::cout << "ok" << std::endl;  
//  
//    return 0;  
//}  

////////////////////////////////////
//*******************************
//读取矢量数据
//#include "ogrsf_frmts.h"
//int main()
//{
//    GDALAllRegister();
//    GDALDataset   *poDS;
//    CPLSetConfigOption("SHAPE_ENCODING","");  //解决中文乱码问题
//    //读取shp文件
//    poDS = (GDALDataset*) GDALOpenEx("D:/Farsite_7.30/Farsite_7.3/Farsite/bin/output_Perimeters.shp", GDAL_OF_VECTOR, NULL, NULL, NULL );
//    
//    if( poDS == NULL )
//    {
//        printf( "Open failed.\n%s" );
//        return 0;
//    }
//
//    OGRLayer  *poLayer;
//    poLayer = poDS->GetLayer(0); //读取层
//    OGRFeature *poFeature;
//
//    poLayer->ResetReading();
//    int i=0;
//    while( (poFeature = poLayer->GetNextFeature()) != NULL )
//    {
//        //if(poFeature->GetFieldAsDouble("AREA")<1) continue; //去掉面积过小的polygon
//        i=i++;
//        cout<<i<<"  ";
//        OGRFeatureDefn *poFDefn = poLayer->GetLayerDefn();
//        int iField;
//        int n=poFDefn->GetFieldCount(); //获得字段的数目，不包括前两个字段（FID,Shape);
//        for( iField = 0; iField <n; iField++ )
//        {
//            //输出每个字段的值
//            cout<<poFeature->GetFieldAsString(iField)<<"    ";
//
//
//			OGRGeometry* pGeometry = poFeature->GetGeometryRef();
//			if (pGeometry == NULL)
//			{
//				cout<<"Geometry get failed."<<endl;
//				return FALSE;
//			}
//
//			OGRwkbGeometryType geoType = pGeometry->getGeometryType();
//			if (wkbPoint==geoType)
//			{
//			//CString strNodeID = poFeature->GetFieldAsString("NodeID");
//			}
//	
//			else if (wkbLineString==geoType)
//			{
//				OGRLineString* pLineGeo = (OGRLineString*)pGeometry;
//				int numPoint=pLineGeo->getNumPoints();
//				for(int count=0;count<numPoint;count++)
//				{
//					double staX = pLineGeo->getX(count);
//					double staY = pLineGeo->getY(count);
//					cout<<staX<<" "<<staY<<endl;
//				}
//
//			}
//        }
//        cout<<endl;
//        OGRFeature::DestroyFeature( poFeature );
//    }
//    GDALClose( poDS );
//    system("pause");
//    return 1;
//}
////////////////////////////////////////
//*****************


windPolar WindPolarAdd(windPolar& wp1, windPolar& wp2)
{

	windPolar windPolarRul(0,0);
	float realVal=wp1.rate*cos((270-wp1.angle)*M_PI/180.0)+wp2.rate*cos((270-wp2.angle)*M_PI/180.0);
	float virtualVal=wp1.rate*sin((270-wp1.angle)*M_PI/180.0)+wp2.rate*sin((270-wp2.angle)*M_PI/180.0);
	windPolarRul.rate=sqrt(realVal*realVal+virtualVal*virtualVal);
	if(fabs(windPolarRul.rate)<0.001)
	{
		windPolarRul.rate=0;	
	}

	//if(abs(realVal-0.001)>0)
	//{
	//	windPolarRul.angle=atan(virtualVal/realVal)*180/M_PI;	
	//}
	//else
	//{
	//	if(virtualVal>0)
	//	{
	//		windPolarRul.angle=90;			
	//	}
	//	else
	//	{
	//		windPolarRul.angle=270;		
	//	}	
	//}
	windPolarRul.angle=atan2(virtualVal, realVal)*180/M_PI;
	windPolarRul.angle=(int)(270-windPolarRul.angle)%360; 
//	windPolarRul.angle+=180;
//	windPolarRul.angle=(int)(90-windPolarRul.angle)%360;
	return windPolarRul;
}

void mirrorAngle(AsciiGrid<double>& TargetData)
{
	    for(int i=0; i<TargetData.get_nRows(); i++)
    {
        for(int j=0; j<TargetData.get_nCols(); j++)
        {
			if(TargetData.get_cellValue(i,j)!=TargetData.get_noDataValue())
			{
				float dataValue=TargetData.get_cellValue(i,j);
				TargetData.set_cellValue(i,j,dataValue+180);	

			
			
			}

        }
    }
}

//RJT添加，用以调参，对林火蔓延速度进行乘积
void CalSpeed(AsciiGrid<double>& TargetData)
{
	for(int i=0; i<TargetData.get_nRows(); i++)
	{
		for(int j=0; j<TargetData.get_nCols(); j++)
		{
			if(TargetData.get_cellValue(i,j)!=TargetData.get_noDataValue())
			{
				float dataValue=TargetData.get_cellValue(i,j);
				TargetData.set_cellValue(i,j,dataValue);	

			}

		}
	}
}



		//计算辐射风
void generateRadiationWind( AsciiGrid<double> )
{





}

//耦合风场计算
//bool coupledWindCalculate(AsciiGrid<double>& RadiationWindRate,AsciiGrid<double>& RadiationWindDir,
//	                      AsciiGrid<double>& OgrinalWindRate,AsciiGrid<double>& OgrinalWindDir)
//{
//
//	AsciiGrid<double> coupledWindRateRul(OgrinalWindRate);
//	AsciiGrid<double> coupledWindDirRul(OgrinalWindDir);
//
//	double xCoordTemp=-1;
//	double yCoordTemp=-1;
//
//
//	//AsciiGrid<T>B(A);
//    for(int i=0; i<OgrinalWindRate.get_nRows(); i++)
//    {
//        for(int j=0; j<OgrinalWindRate.get_nCols(); j++)
//        {
//			if(OgrinalWindRate.get_cellValue(i,j)!=OgrinalWindRate.get_noDataValue()&& RadiationWindRate.get_cellValue(i, j) != RadiationWindRate.get_noDataValue()
//				&& OgrinalWindDir.get_cellValue(i, j) != OgrinalWindDir.get_noDataValue() && RadiationWindDir.get_cellValue(i, j) != RadiationWindDir.get_noDataValue())
//			{
//				//computes (xCoord, yCoord) in projected coordinates
//				OgrinalWindRate.get_cellPosition(i,j,&xCoordTemp,&yCoordTemp);
//
//				if(xCoordTemp!=-1||yCoordTemp!=-1)
//				{
//					int numX=-1;
//					int numY=-1;
//					RadiationWindRate.get_cellIndex(xCoordTemp,yCoordTemp,&numX,&numY);
//					if(numX!=-1||numY!=-1)
//					{
//						windPolar RadiationWindPolar(RadiationWindRate.get_cellValue(numX,numY),
//												RadiationWindDir.get_cellValue(numX,numY));
//						windPolar OgrinalWindPolar(OgrinalWindRate.get_cellValue(i,j),
//												OgrinalWindDir.get_cellValue(i,j));
//						windPolar windPolarRul= WindPolarAdd(RadiationWindPolar,OgrinalWindPolar);
//
//						coupledWindRateRul.set_cellValue(i,j,windPolarRul.rate);
//						coupledWindDirRul.set_cellValue(i,j,windPolarRul.angle);
//
//					}	
//					xCoordTemp=-1;
//					yCoordTemp=-1;
//				
//				}
//				//if(RadiationWindRate.get_cellValue(i,j)!=RadiationWindRate.get_noDataValue())
//				//{
//				//	//叠加计算风场	
//				//
//				//
//				//
//				//}
//
//			
//			
//			}
//			else
//			{
//				coupledWindRateRul.set_cellValue(i, j, OgrinalWindRate.get_cellValue(i, j));
//				coupledWindDirRul.set_cellValue(i, j, OgrinalWindDir.get_cellValue(i, j));
//			}
//			//windPolar
//            //if(data(i,j)==data.getNoDataValue() || A.data(i,j)==A.data.getNoDataValue())
//            //{
//            //    B.data(i,j) = B.data.getNoDataValue();
//            //    continue;
//            //}
//            //B.data(i,j) = data(i,j) + A.data(i,j);
//        }
//    }
//
//
//	coupledWindRateRul.write_Grid("D:\\Farsite\\Debug\\coupled\\coupledWindRate.asc",2);
//	coupledWindDirRul.write_Grid("D:\\Farsite\\Debug\\coupled\\coupledWindDir.asc",2);
//
//
//	return 1;
//}


//void WriteKmz(AsciiGrid<double>& Rate,		//速度
//				AsciiGrid<double>& Dir,		//方向
//				int kmzResolution,			//精度
//				std::string kmlFile,		//kzl文件位置
//				std::string kmzFile,		//kzm文件位置
//				std::string demFileName,	//高程文件
//				std::string legFile,		//设置图例文件         ./legFile.bmp
//				std::string dateTimeLegFile,//设置图例文件  ./dateTime.bmp
//				double googLineWidth=1.0f		//1.0
//				)
//{
//			KmlVector ninjaKmlFiles;
//
//			AsciiGrid<double>* angTempGrid = new AsciiGrid<double> (Dir.resample_Grid(kmzResolution, AsciiGrid<double>::order0));  //resample_Grid返回AsciiGrid对象，order0为0阶插值方法
//			AsciiGrid<double>* velTempGrid = new AsciiGrid<double> (Rate.resample_Grid(kmzResolution, AsciiGrid<double>::order0));
//			ninjaKmlFiles.setKmlFile(kmlFile);
//			ninjaKmlFiles.setKmzFile(kmzFile);
//			ninjaKmlFiles.setDemFile(demFileName);
//
//
//			ninjaKmlFiles.setLegendFile(legFile);
//
//			boost::local_time::time_zone_ptr tz(new boost::local_time::posix_time_zone("UTC+8")); 
//			boost::posix_time::ptime pt(boost::gregorian::date(2018, 4, 28), boost::posix_time::time_duration(12, 0, 0)); 
//			boost::local_time::local_date_time ninjaTime(pt, tz); 
//			
//			ninjaKmlFiles.setDateTimeLegendFile(dateTimeLegFile, ninjaTime);
//			ninjaKmlFiles.setSpeedGrid(*velTempGrid, velocityUnits::metersPerSecond);
//			ninjaKmlFiles.setDirGrid(*angTempGrid);
//
//            ninjaKmlFiles.setLineWidth(googLineWidth);
//			ninjaKmlFiles.setTime(ninjaTime);
//			//if(input.initializationMethod == WindNinjaInputs::wxModelInitializationFlag)
//			//{
//			    //std::vector<boost::local_time::local_date_time> times(wxInit->getTimeList(input.ninjaTimeZone));
//			    //ninjaKmlFiles.setWxModel(wxInit->getForecastIdentifier(), times[0]);
//			//}
//
//			if(ninjaKmlFiles.writeKml(KmlVector::equal_interval))
//			{
//				if(ninjaKmlFiles.makeKmz())
//					ninjaKmlFiles.removeKmlFile();
//			}
//
//
//
//
//}
void coupled(string vel,string ang,string ros,string dir,string couplevel,string coupledir)
{
	AsciiGrid<double> g_RadiationWindRate(vel);     //风
	/*g_RadiationWindRate.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");*/
	AsciiGrid<double> g_RadiationWindDir(ang);
	/*g_RadiationWindDir.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");*/
	AsciiGrid<double> g_OgrinalWindRate(ros);//火
	/*g_OgrinalWindRate.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");*/
	AsciiGrid<double> g_OgrinalWindDir(dir);//修改前OgrinalWindDir.asc
	/*g_OgrinalWindDir.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");*/
	mirrorAngle(g_OgrinalWindDir);
	CalSpeed(g_OgrinalWindRate);
	AsciiGrid<double> coupledWindRateRul(g_OgrinalWindRate);
	AsciiGrid<double> coupledWindDirRul(g_OgrinalWindDir);

	double xCoordTemp = -1;
	double yCoordTemp = -1;


	//AsciiGrid<T>B(A);
	for (int i = 0; i < g_OgrinalWindRate.get_nRows(); i++)
	{
		for (int j = 0; j < g_OgrinalWindRate.get_nCols(); j++)
		{
			if (g_OgrinalWindRate.get_cellValue(i, j) != g_OgrinalWindRate.get_noDataValue() && g_RadiationWindRate.get_cellValue(i, j) != g_RadiationWindRate.get_noDataValue()
				&& g_OgrinalWindDir.get_cellValue(i, j) != g_OgrinalWindDir.get_noDataValue() && g_RadiationWindDir.get_cellValue(i, j) != g_RadiationWindDir.get_noDataValue())
			{
				//computes (xCoord, yCoord) in projected coordinates
				g_OgrinalWindRate.get_cellPosition(i, j, &xCoordTemp, &yCoordTemp);

				if (xCoordTemp != -1 || yCoordTemp != -1)
				{
					int numX = -1;
					int numY = -1;
					g_RadiationWindRate.get_cellIndex(xCoordTemp, yCoordTemp, &numX, &numY);
					if (numX != -1 || numY != -1)
					{
						windPolar RadiationWindPolar(g_RadiationWindRate.get_cellValue(numX, numY),
							g_RadiationWindDir.get_cellValue(numX, numY));
						windPolar OgrinalWindPolar(g_OgrinalWindRate.get_cellValue(i, j),
							g_OgrinalWindDir.get_cellValue(i, j));
						windPolar windPolarRul = WindPolarAdd(RadiationWindPolar, OgrinalWindPolar);

						coupledWindRateRul.set_cellValue(i, j, windPolarRul.rate);
						coupledWindDirRul.set_cellValue(i, j, windPolarRul.angle);

					}
					xCoordTemp = -1;
					yCoordTemp = -1;

				}
				//if(RadiationWindRate.get_cellValue(i,j)!=RadiationWindRate.get_noDataValue())
				//{
				//	//叠加计算风场	
				//
				//
				//
				//}



			}
			else
			{
				coupledWindRateRul.set_cellValue(i, j, g_RadiationWindRate.get_cellValue(i, j));
				coupledWindDirRul.set_cellValue(i, j, g_RadiationWindDir.get_cellValue(i, j));
			}
			//windPolar
			//if(data(i,j)==data.getNoDataValue() || A.data(i,j)==A.data.getNoDataValue())
			//{
			//    B.data(i,j) = B.data.getNoDataValue();
			//    continue;
			//}
			//B.data(i,j) = data(i,j) + A.data(i,j);
		}
	}
	coupledWindRateRul.write_Grid(couplevel, 2);
	coupledWindDirRul.write_Grid(coupledir, 2);
}
//void main()
//{
//
//	AsciiGrid<double> g_RadiationWindRate("D:\\Farsite\\Debug\\fireData\\_SpreadRate.asc");     //这个是风场数据
//	g_RadiationWindRate.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");
//	AsciiGrid<double> g_RadiationWindDir("D:\\Farsite\\Debug\\fireData\\_SpreadDirection.asc");//风场数据
//	g_RadiationWindDir.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");
//	AsciiGrid<double> g_OgrinalWindRate("D:\\Farsite\\Debug\\11-02-2009_1300_90m_vel.asc");//火场数据
//	g_OgrinalWindRate.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");
//	AsciiGrid<double> g_OgrinalWindDir("D:\\Farsite\\Debug\\11-02-2009_1300_90m_ang.asc");//火场数据
//	g_OgrinalWindDir.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");
//
//	mirrorAngle(g_OgrinalWindDir); //FARSITE中输出的林火蔓延方向是相反的
//
//	//CalSpeed(g_OgrinalWindRate);
//
//	coupledWindCalculate(g_RadiationWindRate,g_RadiationWindDir,g_OgrinalWindRate,g_OgrinalWindDir);
//		
//
//	//windPolar g_wp1(0.5,30),g_wp2(0.42333,210);
//
//	//windPolar g_wp3=WindPolarAdd(g_wp1,g_wp2);
//
//	//cout<<g_wp3.rate<<"    "<<g_wp3.angle <<endl;
//
//
//	//功能：转换文件格式：使asc文件转换为kmz文件格式。生成kmz文件：读取两个asc文件，包括速度和方向
//	//AsciiGrid<double> g_OgrinalFireRate("D:/Farsite/Farsite/Debug/11-02-2009_1500_90m_vel.asc");
//	//	g_OgrinalFireRate.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");
//	//AsciiGrid<double> g_OgrinalFireDir("D:/Farsite/Farsite/Debug/11-02-2009_1500_90m_ang.asc");
//	//	g_OgrinalWindDir.set_prjString("+proj=utm +zone=50 +ellps=WGS84 +datum=WGS84 +units=m +no_defs");
//
//	//	//mirrorAngle(g_OgrinalFireDir);             //角度加180°
//
//	//	WriteKmz(g_OgrinalFireRate,				 //速度
//	//	g_OgrinalFireDir,						 //方向
//	//	30,										//精度
//	//	"D:/Farsite/Farsite/coupledWind/FireVec.kml",			//kzl文件位置
//	//	"D:/Farsite/Farsite/coupledWind/FireVec.kmz",			//kzm文件位置
//	//	"D:/Farsite/Farsite/coupledWind/elevation_90.asc",		//高程文件
//	//	"D:/Farsite/Farsite/coupledWind/legfile.bmp",			//设置图例文件         ./legFile.bmp
//	//	"D:/Farsite/Farsite/coupledWind/dateTime.bmp",			//设置图例文件  ./dateTime.bmp
//	//	1.0);
//
//	//	//生成高程数据
//	//	AsciiGrid<double> Elevation1(44,42,504661.3649369f,2774973.226139f,90,400,"");
//	//	Elevation1.set_noDataValue(-9999);
//	//	Elevation1.write_Grid("D:/Farsite/Farsite/coupledWind/Elevation400.asc",-1);
//
//	//	AsciiGrid<double> Elevation2(44,42,504661.3649369f,2774973.226139f,90,10,"");
//	//	Elevation2.set_noDataValue(-9999);
//	//	Elevation2.write_Grid("D:/Farsite/Farsite/coupledWind/Elevation10.asc",-1);
//
//	//	AsciiGrid<double> Elevation3(44,42,504661.3649369f,2774973.226139f,90,100,"");
//	//	Elevation3.set_noDataValue(-9999);
//	//	Elevation3.write_Grid("D:/Farsite/Farsite/coupledWind/Elevation100.asc",-1);
//
//
//
//	//	//生成风速数据
//	//	AsciiGrid<double> WindRate1(44,42,504661.3649369f,2774973.226139f,90,10,"");
//	//	WindRate1.set_noDataValue(-9999);
//	//	WindRate1.write_Grid("D:/Farsite/Farsite/coupledWind/WindRate1.asc",-1);
//
//
//	//	//生成可燃物数据
//	//	AsciiGrid<double> FuelType1(44,42,504661.3649369f,2774973.226139f,90,-9999,"");
//	//	for(int i=5;i<36;i++)
//	//	{
//	//		for(int j=6;j<35;j++)
//	//		{
//	//		    FuelType1.set_cellValue(i,j,145);
//	//		}
//	//	}	
//	//	FuelType1.set_noDataValue(-9999);
//	//	FuelType1.write_Grid("E:/Zx/firesite/Create Kmj/windFire/windData/FuelType145.asc",-1);
//
//
//
//	//	AsciiGrid<double> FuelType2(44,42,504661.3649369f,2774973.226139f,90,-9999,"");
//	//	for(int i2=5;i2<36;i2++)
//	//	{
//	//		for(int j2=6;j2<35;j2++)
//	//		{
//	//			FuelType2.set_cellValue(i2,j2,144);
//	//		}
//	//	}	
//	//	FuelType2.set_noDataValue(-9999);
//	//	FuelType2.write_Grid("E:/Zx/firesite/Create Kmj/windFire/windData/FuelType144.asc",-1);
//
//
//
//	//	AsciiGrid<double> FuelType3(44,42,504661.3649369f,2774973.226139f,90,-9999,"");
//	//	for(int i2=5;i2<36;i2++)
//	//	{
//	//		for(int j2=6;j2<35;j2++)
//	//		{
//	//			FuelType3.set_cellValue(i2,j2,104);
//	//		}
//	//	}	
//	//	FuelType3.set_noDataValue(-9999);
//	//	FuelType3.write_Grid("E:/Zx/firesite/Create Kmj/windFire/windData/FuelType104.asc",-1);
//
//
//
//
//
//}