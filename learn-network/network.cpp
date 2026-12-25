#include <iostream>

using namespace std;

int main() {
    float x1 = 0.0;
    float x2 = 0.0;
    
    float h1 = 0.0;
    float h2 = 0.0;

    float prediction = 0.0;
    return 0;
}

float relu(float val) {
    if (val <= 0) {
        return 0;
    }

    return val;
}

void forwardProp(float& x1, float& x2, float& h1, float& h2, float& prediciton) {
    
}