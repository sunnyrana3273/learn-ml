#include <iostream>
#include <cmath>

using namespace std;

int main() {
    vector<vector<float>> weights = {
        {0.0, 0.0}, 
        {0.0, 0.0},
        {0.0, 0.0}
    };

    vector<float> biases = {
        0.0,
        0.0,
        0.0
    };



    return 0;
}

// activation function, 0's out negative values
float relu(float val) {
    if (val <= 0) {
        return 0;
    }

    return val;
}

// returns predicted (y^hat)
float forwardPass(float x1, float x2, vector<vector<float>>& weights, vector<float> biases) {
    float z1 = (x1 * weights[0]) + (x2 * weights[1]) + biases[0];

    float z2 = (x1 * weights[2]) + (x2 * weights[3]) + biases[1];
    
    float h1 = relu(z1);
    float h2 = relu(z2);

    float prediction = (h1 * weights[4]) + (h2 * weights[5]) + biases[2];

    return prediction;
}

float loss (float prediction, float expected) {
    return pow((expected - prediction), 2);
}

float averageLoss(const vector<vector<float>>& examples, float x1, float x2, vector<vector<float>>& weights, vector<float> biases) {
    
}


