/******************************************************************************
 *
 * $Id: Array2D.h 1307 2012-05-22 21:30:42Z cody.posey $
 *
 * Project:  WindNinja
 * Purpose:  Class for storing and operating on 2D Arrays built from vectors
 * Author:   Cody Posey <cody.posey85@gmail.com>
 *
 ******************************************************************************
 *
 * THIS SOFTWARE WAS DEVELOPED AT THE ROCKY MOUNTAIN RESEARCH STATION (RMRS)
 * MISSOULA FIRE SCIENCES LABORATORY BY EMPLOYEES OF THE FEDERAL GOVERNMENT
 * IN THE COURSE OF THEIR OFFICIAL DUTIES. PURSUANT TO TITLE 17 SECTION 105
 * OF THE UNITED STATES CODE, THIS SOFTWARE IS NOT SUBJECT TO COPYRIGHT
 * PROTECTION AND IS IN THE PUBLIC DOMAIN. RMRS MISSOULA FIRE SCIENCES
 * LABORATORY ASSUMES NO RESPONSIBILITY WHATSOEVER FOR ITS USE BY OTHER
 * PARTIES,  AND MAKES NO GUARANTEES, EXPRESSED OR IMPLIED, ABOUT ITS QUALITY,
 * RELIABILITY, OR ANY OTHER CHARACTERISTIC.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 *
 *****************************************************************************/

//主要分为构造函数部分、函数部分和重载部分


#ifndef ARRAY2D_H
#define ARRAY2D_H

#include "Array2D.h"
#include <assert.h>
#include <vector>
#include <limits>
#include <algorithm>
#include <iostream>
/**
 * @class Array2D
 * @brief Container for any template data type that uses a 1-dimensional vector to store 2-dimensional data using [row * numberColumns + columns] zero based format.
 *
 */
namespace NINJA_NAMESPACE
{

template<typename T>
class Array2D
{
  public:
	//构造函数
    Array2D();//创建一个空的二维数组对象。
    Array2D(unsigned nRows, unsigned nCols);//创建一个指定行数和列数的二维数组对象。
    Array2D(unsigned nRows, unsigned nCols, T noDataVal);//创建一个指定行数和列数，且设置了无效数据值的二维数组对象。
    Array2D(const Array2D& A);//复制构造函数，用于创建一个与给定数组相同的新数组。
    ~Array2D();//析构函数，用于释放对象占用的内存。

	//获取数组的行数和列数。
    int get_numRows() const;
    int get_numCols() const;
	//设置数组的行数和列数。
    void set_numRows(unsigned int m);
    void set_numCols(unsigned int n);
	//设置矩阵的行数、列数、无效数据值，并可以选择设置默认值。
    void setMatrix(unsigned nRows, unsigned nCols, T noDataVal);
    void setMatrix(unsigned nRows, unsigned nCols, T noDataVal, T defaultValue);
	//获取数组的大小。
    unsigned size() const;
	//检查数组是否包含无效数据值。
    bool hasNoDataValues() const;
	//设置和获取数组的无效数据值。
    void setNoDataValue(T nDV);
    T getNoDataValue() const;
	//获取数组的最大值、最小值和平均值。
    T Arraymax() const;
    T Arraymin() const;
    double Arraymean() const;
	//对数组数据进行升序排序。
    double* sortData();   //升序排列
	//打印数组到控制台或将数组写入指定文件。
    void dumpMatrix();
    void dumpMatrix(std::string file);

	//重载了括号运算符，等号运算符，以及相等和不相等运算符，以便更方便地访问、赋值和比较数组。
    T& operator()(unsigned i, unsigned j);
    const T& operator()(unsigned const i, unsigned const j) const;
    Array2D& operator=(const T data);
    Array2D& operator=(const Array2D& rhs);
    bool operator==(const Array2D& rhs);
    bool operator!=(const Array2D& rhs);
    
  private:
    std::vector<T> matrix;   //matrix：容器vector类对象
    unsigned int rows;
    unsigned int cols;
    T noDataValue;
};


//构造函数部分
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
//                          Constructors
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


/**
*@brief default constructor
*/
//这意味着在创建 Array2D 类的对象时，会自动调用这个构造函数，并将数组的行数和列数初始化为 0，同时将无效数据值初始化为 -9999.0。
template<typename T>
Array2D<T>::Array2D()
{
    this->setMatrix(0,0, -9999.0);// 调用 setMatrix 函数，传递 0 行、0 列和 -9999.0 作为初始参数
}


/**
*@brief constructor that sets number of rows and columns
*/
template<typename T>
Array2D<T>::Array2D(unsigned nRows, unsigned nCols)
{
	// 检查 matrix 是否非空，如果非空，则清空其内容
    if(!matrix.empty())
    {
        matrix.clear(); //Calls the destructor on all elements of matrix if not empty(调用 matrix 中元素的析构函数，清空容器内容)
        std::vector<T>(matrix).swap(matrix); //Swap trick to free up memory, may not be needed(使用 swap trick 释放内存，可能不是必需的)
    }

	// 设置数组的行数和列数
    rows = nRows;
    cols = nCols;

	// 重新调整 matrix 容器的大小以适应新的行列数
    matrix.resize(rows * cols); //Reserves size needed for matrix(调整容器大小，为数组元素分配空间)
	/*
	void resize (size_type n);
	void resize (size_type n, value_type val);

	resize函数重新分配大小，改变容器的大小，并且创建对象
	 
	当n小于当前size()值时候，vector首先会减少size()值 保存前n个元素，然后将超出n的元素删除(remove and destroy)

	当n大于当前size()值时候，vector会插入相应数量的元素 使得size()值达到n，并对这些元素进行初始化，如果调用上面的第二个resize函数，指定val，vector会用val来初始化这些新插入的元素*/
}


/**
*@brief constructor that sets number of rows, columns, and no data value
*/
template<typename T>
Array2D<T>::Array2D(unsigned nRows, unsigned nCols, T noDataVal)
{
    noDataValue = noDataVal;

	//如果不为空，则将里面元素清理，并减少所占用的内存空间
    if(!matrix.empty())
    {
        matrix.clear(); //只能清除元素，但是所占用的内存空间依然和之前一样
        std::vector<T>(matrix).swap(matrix); //若要使占用的内存空间动态缩小，使用swap，
												/*vector<int>().swap(ivec); 或者如下所示 加一对大括号都可以，意思一样的：
												{
													std::vector<int> tmp;   
													ivec.swap(tmp);
												}  */
    }

    rows = nRows;
    cols = nCols;

    matrix.resize(rows * cols); //Reserves exact size needed for matrix
    matrix.assign(matrix.size(), noDataValue);
}



/**
*@brief constructor that sets this Array2D object equal to another
*/
//复制构造函数，用于创建一个与给定数组相同的新数组
template<typename T>
Array2D<T>::Array2D(const Array2D& A)
{
    if(&A != this)// 检查是否正在复制自身
        {
			// 复制给定数组的行数、列数和无效值
            cols = A.cols;
            rows = A.rows;
            noDataValue = A.noDataValue;

			// 复制给定数组的数据
            matrix = A.matrix;
        }
}


/**
*@brief default destructor
*/
//释放对象占用的资源
template<typename T>
Array2D<T>::~Array2D()
{
	// 析构函数中没有特殊的清理工作，因为 std::vector 在其析构函数中负责释放内存
}


//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
//                          Functions
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


/**
*@return number of rows in array
*/
//返回行数
template<typename T>       
int Array2D<T>::get_numRows() const
{
    return rows;
}

/**
*@return number of columns in array
*/
//返回列数
template<typename T>         
int Array2D<T>::get_numCols() const
{
    return cols;
}

/**
*@param m sets number of rows to m
*/
//设置行数
template<typename T>           
void Array2D<T>::set_numRows(unsigned int m) 
{
    rows = m;
}

/**
*@param n sets number of columns to n
*/
//设置列数
template<typename T>               
void Array2D<T>::set_numCols(unsigned int n) 
{
    cols = n;
}

/**
*@brief resizes the matrix and fills empty space with no data value if needed
*@param nRows rows in matrix
*@param nCols columns in matrix
*@param noDataVal no data value for matrix
*/
//调整矩阵的大小，并在需要时用无数据值填充空白空间
template<typename T>        
void Array2D<T>::setMatrix(unsigned nRows, unsigned nCols, T noDataVal)
{
	//设置行和列及无效值
    rows = nRows;
    cols = nCols;
    noDataValue = noDataVal;
	// 重新调整矩阵的大小，并用给定的无效值初始化所有元素
    matrix.resize(cols*rows, noDataValue);
}

/**
*@brief resizes the matrix, sets the no data value, and fills empty space with default value if needed
*@param nRows rows in matrix
*@param nCols columns in matrix
*@param noDataVal no data value for matrix
*@param defaultValue default value for empty cells in matrix
*/
//调整矩阵的大小，设置无数据值，并在需要时用默认值填充空白空间
template<typename T>          
void Array2D<T>::setMatrix(unsigned nRows, unsigned nCols, T noDataVal, T defaultValue)
{
	// 设置行和列及无效值
    rows = nRows;
    cols = nCols;
    noDataValue = noDataVal;
	// 重新调整矩阵的大小，并用给定的无效值初始化所有元素
    matrix.resize(cols*rows, defaultValue);//重新改变matrix容器大小，大小设置为cols*rows，并使用defaultValue赋值
}

/**
*@brief get size of Array2D object, which is just size of matrix
*@return number of elements in matrix
*/
//获取matrix大小，返回矩阵中元素的总数
template<typename T>
inline unsigned Array2D<T>::size() const
{
	// 返回矩阵中元素的总数
    return matrix.size();
}

/**
*@brief check if any no data values are present
*@当matrix中存在NoDataValues时，返回true
*/
//检查矩阵是否包含无效数据值
template<typename T>
inline bool Array2D<T>::hasNoDataValues() const
{
	// 使用 std::find 在矩阵中查找无效数据值
	// 如果找到，则返回 true，否则返回 false
    if(std::find(matrix.begin(), matrix.end(), noDataValue) != matrix.end()) {
        return true;// 矩阵中包含无效数据值
    } else {
        return false;// 矩阵中没有包含无效数据值

    }

}

/**
*@brief sets the no data value
*@param nDV no data value
*/
//设置矩阵的无效数据值
template<typename T>
inline void Array2D<T>::setNoDataValue(T nDV)
{
	// 将成员变量 noDataValue 设置为传入的参数值
    noDataValue = nDV;
}

/**
*@brief returns no data value
*@return current no data value
*/
//获取矩阵的无效数据值
template<typename T>
inline T Array2D<T>::getNoDataValue() const
{
    return noDataValue;// 返回成员变量 noDataValue 的值
}

/**
*@brief return max element of template type contained within matrix
*@return returns the max template value
*/
//获取矩阵中的最大值
template<typename T>
inline T Array2D<T>::Arraymax() const
{
    T Arraymax;
    Arraymax = std::numeric_limits<double>::min();// 初始化 Arraymax 为 double 类型的最小值

    for(int i = rows - 1;i >= 0;i--)       //从左下角开始遍历
    {
        for (int j = 0; j < cols; j++)
        {
            if(matrix[i * cols + j] > Arraymax && matrix[i * cols + j] != noDataValue)
            {
                Arraymax = matrix[i * cols + j];// 如果当前元素大于 Arraymax 且不是无效数据值，则更新 Arraymax
            }
        }
    }

    return Arraymax;// 返回矩阵中的最大值
}

/**
*@brief return min element of template type contained within matrix
*@return returns the min template value
*/
//获取矩阵中的最小值
template<typename T>
inline T Array2D<T>::Arraymin() const
{
    T Arraymin;
    Arraymin = std::numeric_limits<double>::max();// 初始化 Arraymin 为 double 类型的最大值

    for(int i = rows - 1;i >= 0;i--)
    {
        for (int j = 0; j < cols; j++)
        {
            if(matrix[i * cols + j] < Arraymin && matrix[i * cols + j] != noDataValue)
            {
                Arraymin = matrix[i * cols + j];// 如果当前元素小于 Arraymin 且不是无效数据值，则更新 Arraymin
            }
        }
    }

    return Arraymin;// 返回矩阵中的最小值
}

/**
*@brief return mean element of template type contained within matrix
*@return returns the mean template value
*/
//计算矩阵中所有有效数据的平均值
template<typename T>
inline double Array2D<T>::Arraymean() const
{
    double Arraymean = 0;
    T sum = 0;
    for(int i = rows - 1; i >= 0; i--)
    {
        for (int j = 0; j < cols; j++)
        {
            sum += matrix[i * cols + j];// 累加矩阵中所有元素的值
        }
    }

    Arraymean = sum / matrix.size();// 计算平均值
    return Arraymean;// 返回平均值
}

/**
*@brief uses quicksort method to sort data within matrix
*@return returns a pointer to the new sorted data array
*/
//使用 std::sort 函数对矩阵中的数据进行升序排列，并将结果存储在新的数组中
template<typename T>
double* Array2D<T>::sortData()       //使用Vector中的sort函数进行升序排列  ，降序排列是接收三个参数的sort函数
{
	// 创建一个新的数组，用于存储排序后的数据
    double* sorted = new double[matrix.size()];
	// 将矩阵中的数据复制到新数组中
    for(int i=0; i<matrix.size(); i++)
    {
        sorted[i] = matrix[i];
    }
	// 使用 std::sort 函数对新数组进行升序排序
    std::sort(sorted, sorted + matrix.size());
	// 返回排序后的数组
    return sorted;
}

/**
*@brief dumps all matrix data to stdout
*/
//输出所有matrix中的数据，将矩阵的内容输出到标准输出流
template<typename T>
void Array2D<T>::dumpMatrix()
{
	// 从左下角开始遍历矩阵
    for(int x=rows-1; x>=0; x--)
    {
        for(int y=0; y<cols; y++)
        {
			// 输出矩阵中每个元素的值
            std::cout << matrix[x * cols + y];
        }
		// 输出换行符，以便每行结束后换行
        std::cout << "\n";
    }
}

/**
*@brief dumps all matrix data into a file
*@param path path to the file to dump the data into
*/
//将矩阵的内容写入到一个指定的文件中
template<typename T>
void Array2D<T>::dumpMatrix(std::string path)
{
	// 打开文件以供写入，如果文件不存在则创建，如果文件已存在则截断其长度为零
    std::ofstream file;
    file.open(path.c_str(), std::ios::out | std::ios::trunc);
    if(file.is_open())
    {
		// 从左下角开始遍历矩阵
        for(int x=rows-1; x>=0; x--)
        {
            for(int y=0; y<cols; y++)
            {
				// 将矩阵中每个元素的值写入文件
                file << matrix[x * cols + y];
            }
			// 在每行结束后写入换行符
            std::cout << "\n";
        }
        std::cout << "File written";// 输出文件写入成功的消息到标准输出流
        file.close();// 关闭文件
    }
    else std::cout << "Unable to open file.";// 输出文件无法打开的消息到标准输出流
}

//重载部分
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
//                          Operators
//++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

/**
*@brief overloads paranthesis operator to allow setting matrix elements via return value reference to elements
*@param row row of element
*@param col column of element
*@return returns the element at the row and column and a reference to it for setting
*/
//获取矩阵中指定位置 (row 行，col 列) 的元素
template<typename T>
T& Array2D<T>::operator()(unsigned row, unsigned col)
{
    assert (row <= rows || col <= cols);// 使用断言(assert)确保 row 和 col 的值都在有效范围内，即小于矩阵的行数和列数
    return matrix[row * cols + col];
}

/**
*@brief constant overloaded parenthesis operator for returning matrix elements without modifying
*@param row row of element
*@param col column of element
*@return returns the element at the row and column
*/
//获取矩阵中指定位置 (row 行，col 列) 的元素的 const 引用
template<typename T>
const T& Array2D<T>::operator()(unsigned row, unsigned col) const
{
	// 使用断言确保 row 和 col 的值都在有效范围内，即小于矩阵的行数和列数
    assert (row <= rows || col <= cols);   //assert（），若括号中的的命题不成立，程序运行就会崩溃，如果成立，则程序继续往下运行
    return matrix[row * cols + col];
}

/**
*@brief overloads equals operator to set all matrix elements equal to a single template element
*@param data template element to set all elements to
*@return returns a pointer to self
*/
//使用 assign 函数，将容器 matrix 中的所有元素的值都设置为 data。
template<typename T>                       //重载=，将容器matrix中的值全部设置为data
Array2D<T>& Array2D<T>::operator=(const T data)
{
	// 使用 assign 函数将容器 matrix 中的所有元素的值设置为 data
    matrix.assign(matrix.size(), data);

	/*void assign(const_iterator first,const_iterator last);
	void assign(size_type n,const T& x = T());
	
	功能：将区间[first,last)的元素赋值到当前的vector容器中，或者赋n个值为x的元素到vector容器中，这个容器会清除掉vector容器中以前的内容。*/
	
	// 返回 *this，以支持链式赋值
    return *this;
}

/**
*@brief overloads equals operator to set calling Array2D object equal to another
*@param rhs Array2D object to set equal to
*@return returns a pointer to self
*/
//使得两个 Array2D 对象的成员变量（cols、rows、noDataValue）以及容器 matrix 的值相同
template<typename T>
Array2D<T>& Array2D<T>::operator=(const Array2D& rhs)  //重载赋值=，使cols、rows、noDataValue、matrix值相同
{
	// 将 rhs 的成员变量值赋给当前对象
    this->cols = rhs.cols;
    this->rows = rhs.rows;
    this->noDataValue = rhs.noDataValue;
	// 使用 vector 的赋值操作符，将 rhs 的 matrix 复制给当前对象的 matrix
    matrix = rhs.matrix;
	// 返回 *this，以支持链式赋值
    return *this;
}

/**
*@brief overloaded equal to operator to determine if 2 Array2D objects are identical
*@param rhs Array2D object to compare to
*@return return true if matrix obects within are equal, false otherwise
*/
template<typename T>
bool Array2D<T>::operator==(const Array2D& rhs) //重载==，如果cols、rows、noDataValue、matrix相同，则返回true
{
    if(this->cols == rhs.cols && this->rows == rhs.rows && this->noDataValue == rhs.noDataValue && matrix == rhs.matrix)
        return true;
    else
        return false;
}

/**
*@brief overloaded not equal operator to determine if 2 Array2D objects are identical
*@param rhs Array2D object to compare to
*@return return true if matrix obects within are not equal, false otherwise
*/
template<typename T>
bool Array2D<T>::operator!=(const Array2D& rhs)  //重载！=，如果cols、rows、noDataValue、matrix相同，则返回false
{
    if(this->cols == rhs.cols && this->rows == rhs.rows && this->noDataValue == rhs.noDataValue && matrix == rhs.matrix)
        return false;
    else
        return true;
}

}

#endif /* ARRAY2D_H */
