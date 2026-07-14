/*
 * NOTICE OF RELEASE TO THE PUBLIC DOMAIN
 *
 * This work was created using public funds by employees of the
 * USDA Forest Service's Fire Science Lab and Systems for Environmental
 * Management.  It is therefore ineligible for copyright under title 17,
 * section 105 of the United States Code.  You may treat it as you would
 * treat any public domain work: it may be used, changed, copied, or
 * redistributed, with or without permission of the authors, for free or
 * for compensation.  You may not claim exclusive ownership of this code
 * because it is already owned by everyone.  Use this software entirely
 * at your own risk.  No warranty of any kind is given.
 *
 * FARSITE is a trademark owned by Mark Finney.  You may not call derived
 * works by the name FARSITE without explicit written permission.
 *
 * A copy of 17-USC-105 should have accompanied this distribution in the file
 * 17USC105.html.  If not, you may access the law via the US Government's
 * public websites:
 *   - http://www.copyright.gov/title17/92chap1.html#105
 *   - http://www.gpoaccess.gov/uscode/  (enter "17USC105" in the search box.)
 */
//------------------------------------------------------------------------------
//
//	burnupc.h
//
//------------------------------------------------------------------------------
#ifndef BURNUPPROGRAM
#define BURNUPPROGRAM

#define MAXNO 20
#define MAXTYPES 3
#define MAXKL  (MAXNO * ( MAXNO + 1 ) / 2 + MAXNO )
#define MXSTEP 20
#define SWITCHOUTSIDE 0
#define SWITCHINSIDE 1
#include "splinex.h"
//#ifdef WIN32
#include "fsxsync.h"
//#endif


typedef struct
{
	double wdry;
	double htval;
	double fmois;
	double dendry;
	double sigma;
	double cheat;
	double condry;
	double tpig;
	double tchar;
	double ash;
} FuelStruct;


typedef struct
{
	double time;
	double wdf;
	double ff;
} BurnStruct;


class BurnUp
{
	BurnStruct* bs;
	long nruns, now, ntimes, number, ma;
	double fi, ti, u, d, tamb, ak, r0, dr, dt, wdf, dfm;
	double FintSwitch;
	double wd0, wg0, aa[20];
	double tis, dfi, tdf, fid, fimin, fistart;
	long NumAllocRegrData;
	double* w, * x, * y, * sig;
	double** ux, ** vx;

	double wdry[MAXNO], ash[MAXNO], htval[MAXNO];
	double fmois[MAXNO], dendry[MAXNO], sigma[MAXNO];
	double cheat[MAXNO], condry[MAXNO], alfa[MAXNO];
	double tpig[MAXNO], tchar[MAXNO];
	double flit[MAXNO], fout[MAXNO], work[MAXNO];
	double elam[MAXNO][MAXNO], alone[MAXNO];
	double area[MAXNO], fint[MAXNO];
	double xmat[MAXKL], tdry[MAXKL];
	double tign[MAXKL], tout[MAXKL];
	double wo[MAXKL], wodot[MAXKL];
	double diam[MAXKL], ddot[MAXKL];
	double qcum[MAXKL], tcum[MAXKL];
	double acum[MAXKL];
	double qdot[MAXKL][MXSTEP];

	//-----------------------------
	// emissions stuff here
	//-----------------------------
	double Smoldering[MAXNO + 1];  // last element contains duff mass burning rate
	double Flaming[MAXNO];
	//-----------------------------
	//-----------------------------

	long key[MAXNO];
	//char parts[12][MAXNO], list[12][MAXNO] , infile[12], outfil[12];
	//bool nohist;

	//这些函数定义了 BurnUp 类的主要计算和操作步骤。
	void Arrays(); //用于初始化数组。
	long loc(long k, long l);//用于计算数组中的索引位置。
	double func(double h, double theta);//用于计算火焰长度的函数。
	double ff(double x, double tpfi, double tpig);//用于计算火焰形状的函数。
	bool Start(double tis, long now, long* ncalls);//启动燃烧计算的函数。
	void OverLaps();//用于处理火线的函数。
	double FireIntensity();//计算火线强度的函数。
	double DryTime(double enu, double theta);//计算燃烧时间的函数。
	void Stash(char* HistFile, char* SnapFile, double tis, long now);//存储历史数据的函数。
	void Sorter();//用于对数据进行排序的函数。
	double TIgnite(double tpdr, double tpig, double tpfi, double cond,
		double chtd, double fmof, double dend, double hbar);//计算点燃温度的函数。
	double TempF(double q, double r);//计算温度的函数。
	void HeatExchange(double dia, double tf, double ts, double* hfm,
		double* hbar, double cond, double* en);//计算热交换的函数。
	void DuffBurn(double wdf, double dfm, double* dfi, double* tdf);//计算覆盖物燃烧的函数。
	void Step(double dt, double tin, double fid, long* ncalls);//进行燃烧步进的函数。
	long Nint(double input);//将输入四舍五入到最近的整数。
	bool SetBurnStruct(double tis, long now);//设置燃烧结构的函数。
	bool AllocBurnStruct();//分配燃烧结构内存的函数。
	void FreeBurnStruct();//释放燃烧结构内存的函数。
	bool AllocRegressionData(long ndata);//分配回归数据内存的函数。
	void FreeRegressionData(long ndata);//释放回归数据内存的函数。
	//	long 	LinearModel(long ma, long ndata, double *Chisq);
	void ResetEmissionsData();//重置排放数据的函数。
	//void 	polynom(double x, double a[], long n);

public:
	char Message[256];

	BurnUp();
	~BurnUp();

	bool Burnup();

	// functions added to allow interface with windows
	//这些函数提供了与 BurnUp 类交互的接口，包括设置和获取燃烧参数、运行燃烧模拟、获取结果等。
	bool StartLoop();//启动主循环的函数。
	bool BurnLoop();//运行主燃烧循环的函数。
	bool GetDatFile(char* InFile, long Number);//获取数据文件的函数。
	bool SetFuelInfo(long NumParts, double* datastruct);//设置燃料信息的函数。
	bool SetFuelStruct(long NumParts, FuelStruct* fs);//设置燃料结构的函数。
	bool SetFuelDat(long NumParts, double* drywt, double* ashes, double* hots,
		double* fms, double* dryd, double* sigs, double* cpd, double* cond,
		double* tigi, double* tchi);//设置燃料数据的函数。
	bool SetFireDat(long NumIter, double Fi, double Ti, double U, double D,
		double Tamb, double R0, double Dr, double Dt, double Wdf, double Dfm);//设置火源数据的函数。
	bool CheckData();//检查数据的有效性的函数。
	bool Summary(char* OutFile);//生成摘要信息的函数。
	//     long		GetRegressionCoefficients(double **coefs, long *NumCalcs);
	//     long		RunPolynomialRegression(long Flaming);
	long GetSamplePoints(long Flaming, long Number);//, double **xpts, double **ypts, long *numcalcs);//获取样本点的函数。
	void SetFintSwitch(double fint);//设置燃烧开关的函数。
	long GetFintSwitch();//获取燃烧开关状态的函数。
	bool GetSample(long num, double* xpt, double* ypt);//获取样本数据的函数。
	long GetNumOutputData();//获取输出数据数量的函数。
	bool GetBurnStruct(long Num, BurnStruct* bs);//获取燃烧结构的函数。
};


void polynom(double x, double a[], long);



#endif
